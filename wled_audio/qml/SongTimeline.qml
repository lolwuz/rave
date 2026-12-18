// The cursor is an inspection time in the recorded audio. Moving it never seeks playback.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Templates as T

ColumnLayout {
    id: root
    required property var sections
    required property var intensity
    required property real seconds
    property alias position: cursor.value
    signal inspected(real time)

    Layout.fillWidth: true
    spacing: 6
    function stamp(t, precise = false) {
        const ms = Math.round(Math.max(0, t) * 1000)
        return Math.floor(ms / 60000) + ":" + String(Math.floor(ms / 1000) % 60).padStart(2, "0")
               + (precise ? "." + String(ms % 1000).padStart(3, "0") : "")
    }
    function sectionAt(t) {
        for (const section of sections)
            if (section.start <= t && t < section.end)
                return section.label
        return ""
    }

    RowLayout {
        spacing: 10
        Eyebrow { text: "Intensity" }
        Caption { text: "Select a time to inspect events"; Layout.fillWidth: true; elide: Text.ElideRight }
        Strong {
            text: root.sectionAt(cursor.value)
            Layout.maximumWidth: root.width * 0.3
            elide: Text.ElideRight
        }
        Num { text: root.stamp(cursor.value, true); color: Theme.accent }
    }

    T.Slider {
        id: cursor
        Layout.fillWidth: true
        implicitHeight: 72 + bands.height
        padding: 0
        from: 0
        to: Math.max(0.001, root.seconds)
        hoverEnabled: true
        focusPolicy: Qt.StrongFocus
        Accessible.name: "Inspect song events at " + root.stamp(value, true)
        onMoved: root.inspected(value)

        background: Item {
            Canvas {
                id: bars
                width: parent.width
                height: 66
                property var levels: root.intensity
                property color tint: Theme.accent
                onLevelsChanged: requestPaint()
                onTintChanged: requestPaint()
                onVisibleChanged: if (visible) requestPaint()
                onPaint: {
                    const ctx = getContext("2d")
                    ctx.clearRect(0, 0, width, height)
                    const gradient = ctx.createLinearGradient(0, 0, 0, height)
                    gradient.addColorStop(0, Qt.lighter(tint, 1.3))
                    gradient.addColorStop(0.4, tint)
                    gradient.addColorStop(1, Theme.glow(0.38))
                    ctx.fillStyle = gradient
                    // Preserve peaks even when many samples land in one column.
                    const count = Math.floor(width / 4)
                    for (let i = 0; i < count && levels.length; ++i) {
                        let peak = 0
                        for (let j = Math.floor(i * levels.length / count); j < (i+1) * levels.length / count; ++j)
                            peak = Math.max(peak, levels[j])
                        const h = Math.max(2, Math.round(height * peak))
                        ctx.fillRect(Math.floor(i * width / count), height - h, 3, h)
                    }
                }
            }
            Item {
                id: bands
                anchors.bottom: parent.bottom
                width: parent.width
                height: root.sections.length ? Theme.fs(24) : 0
                clip: true
                Repeater {
                    model: root.sections
                    delegate: Rectangle {
                        required property int index
                        required property var modelData
                        readonly property bool current: cursor.value >= modelData.start && cursor.value < modelData.end
                        x: Math.round(parent.width * modelData.start / cursor.to)
                        width: Math.max(0, Math.round(parent.width * modelData.end / cursor.to) - x - 2)
                        height: parent.height
                        radius: 4
                        color: current ? Theme.glow(0.26) : Theme.ink(index % 2 ? 0.09 : 0.05)
                        Caption {
                            anchors.centerIn: parent
                            width: Math.max(0, parent.width - 10)
                            horizontalAlignment: Text.AlignHCenter
                            elide: Text.ElideRight
                            text: parent.modelData.label
                            color: parent.current ? Theme.text : Theme.text2
                            visible: width > Theme.fs(26)
                        }
                    }
                }
            }
            FocusRing { target: cursor }
        }
        handle: Rectangle {
            x: Math.round((cursor.width - width) * cursor.position)
            width: 2
            height: 66
            color: Theme.text
            Rectangle {
                anchors.horizontalCenter: parent.horizontalCenter
                width: 8; height: 8; radius: 4
                color: Theme.text
            }
        }
        HoverHandler {
            id: pointer
            cursorShape: Qt.PointingHandCursor
        }
        ToolTip {
            visible: pointer.hovered
            x: Math.max(0, Math.min(cursor.width - width, pointer.point.position.x - width / 2))
            y: -height - 4
            readonly property real time: cursor.valueAt(Math.max(0, Math.min(1,
                (pointer.point.position.x - cursor.handle.width / 2) / Math.max(1, cursor.width - cursor.handle.width))))
            text: root.stamp(time, true) + "  " + root.sectionAt(time)
        }
    }

    RowLayout {
        Repeater {
            model: 5
            delegate: Num {
                required property int index
                Layout.fillWidth: true
                Layout.preferredWidth: index === 0 || index === 4 ? 1 : 2
                horizontalAlignment: index === 0 ? Text.AlignLeft : index === 4 ? Text.AlignRight : Text.AlignHCenter
                text: root.stamp(root.seconds * index / 4)
                color: Theme.text3
            }
        }
    }
}
