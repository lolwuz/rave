"""Swarm's GPU particle system. Each visualizer window owns its two state textures."""
from __future__ import annotations

from PySide6.QtCore import QSize
from PySide6.QtGui import (QColor, QRhiColorAttachment, QRhiDepthStencilClearValue,
                           QRhiGraphicsPipeline, QRhiSampler, QRhiShaderResourceBinding,
                           QRhiShaderStage, QRhiTexture, QRhiTextureRenderTargetDescription,
                           QRhiVertexInputLayout, QRhiViewport)


class Nebula:
    # One texel per particle, storing its world position and age.
    SIDE = 128

    def __init__(self, rhi, rp, vs, ubuf, data_tex, smp):
        from .visualizer import _load_shader

        self._resources = []
        self._current = 0

        def create(obj):
            self._resources.append(obj)
            if not obj.create():
                raise RuntimeError(f"Swarm could not create {type(obj).__name__}")
            return obj

        B = QRhiShaderResourceBinding

        def bindings(buf, stage, tex):
            srb = rhi.newShaderResourceBindings()
            items = [B.uniformBuffer(0, stage, buf), B.sampledTexture(1, stage, tex, nearest)]
            if stage == B.StageFlag.VertexStage:
                items.append(B.sampledTexture(2, stage, data_tex, smp))
            srb.setBindings(items)
            return create(srb)

        def pipeline(vertex, fragment, render_pass, srb, stars=False):
            p = rhi.newGraphicsPipeline()
            p.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, vertex),
                               QRhiShaderStage(QRhiShaderStage.Type.Fragment, fragment)])
            p.setVertexInputLayout(QRhiVertexInputLayout())
            p.setRenderPassDescriptor(render_pass)
            p.setShaderResourceBindings(srb)
            if stars:
                p.setTopology(QRhiGraphicsPipeline.Topology.TriangleStrip)
                b = QRhiGraphicsPipeline.TargetBlend()
                b.enable = True
                b.srcColor = b.dstColor = QRhiGraphicsPipeline.BlendFactor.One
                b.srcAlpha = QRhiGraphicsPipeline.BlendFactor.Zero
                b.dstAlpha = QRhiGraphicsPipeline.BlendFactor.One
                p.setTargetBlends([b])
            return create(p)

        try:
            clamp = QRhiSampler.AddressMode.ClampToEdge
            nearest = create(rhi.newSampler(QRhiSampler.Filter.Nearest, QRhiSampler.Filter.Nearest,
                                            QRhiSampler.Filter.None_, clamp, clamp))
            state = [create(rhi.newTexture(QRhiTexture.Format.RGBA32F, QSize(self.SIDE, self.SIDE),
                                           1, QRhiTexture.Flag.RenderTarget)) for _ in range(2)]
            self._rt = [rhi.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(t)))
                        for t in state]
            state_pass = self._rt[0].newCompatibleRenderPassDescriptor()
            self._resources.append(state_pass)
            for rt in self._rt:
                rt.setRenderPassDescriptor(state_pass)
                create(rt)
            self._update = [[bindings(b, B.StageFlag.FragmentStage, t) for t in state] for b in ubuf]
            self._display = [[bindings(b, B.StageFlag.VertexStage, t) for t in state] for b in ubuf]
            self._simulation = pipeline(vs, _load_shader("nebula_step.frag"), state_pass, self._update[0][0])
            self._stars = pipeline(_load_shader("nebula.vert"), _load_shader("nebula.frag"), rp,
                                   self._display[0][0], stars=True)
        except Exception:
            self.release()
            raise

    def step(self, cb, bank):
        """Integrate all the particles in parallel into the alternate texture."""
        cb.beginPass(self._rt[self._current ^ 1], QColor(0, 0, 0, 0), QRhiDepthStencilClearValue(1.0, 0))
        cb.setGraphicsPipeline(self._simulation)
        cb.setViewport(QRhiViewport(0, 0, self.SIDE, self.SIDE))
        cb.setShaderResources(self._update[bank][self._current])
        cb.draw(3)
        cb.endPass()
        self._current ^= 1

    def draw(self, cb, size, bank):
        """Add one camera-facing quad per particle inside the active light pass."""
        cb.setGraphicsPipeline(self._stars)
        cb.setViewport(QRhiViewport(0, 0, size.width(), size.height()))
        cb.setShaderResources(self._display[bank][self._current])
        cb.draw(4, self.SIDE * self.SIDE)

    def release(self):
        for obj in reversed(self._resources):
            obj.destroy()
        self._resources.clear()
