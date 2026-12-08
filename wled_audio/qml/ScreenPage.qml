// Screen: ambient light from the monitor, where the strips hang around it, and its colour.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Rave

PageView {
    title: "Screen"

    SettingGroup {
        title: "Ambient light"
        SettingCard {
            glyph: "video"; title: "Light source"
            content: "Music show, screen colours (like HyperHDR), or screen colours that move with the music"
            Segmented {
                options: K.sources
                current: S.source
                onPicked: function(key) { S.source = key }
            }
        }
        SettingCard {
            glyph: "fitpage"; title: "Monitor"; content: "Which screen the strip follows"
            ComboBox {
                implicitWidth: 320
                model: L.s_monitors
                currentIndex: L.s_monitor_index
                onActivated: function(index) { backend.pickMonitor(index) }
            }
        }
        SettingCard { glyph: "info"; title: "Capture"; content: L.s_status }
    }

    // where the strips hang around the screen: drag them into place
    Card {
        title: "Strip layout"
        spacing: 6
        Caption { text: "Where each strip hangs around the screen. The bars show the light the strips get right now." }
        StripLayout { Layout.fillWidth: true; Layout.preferredHeight: 300 }
    }
    Card {
        title: "Capture area"
        spacing: 6
        Caption { text: "Bottom of the screen, and the LED strip it drives (live)" }
        BandPreview { Layout.fillWidth: true; Layout.preferredHeight: 110 }
    }

    SettingGroup {
        title: "Area"
        SliderCard { glyph: "zoom"; title: "Band height"; content: "How much of the bottom of the screen is averaged"; key: "screen_depth"; lo: 3; hi: 40 }
        SliderCard { glyph: "back"; title: "Strip starts at"; content: "Left edge of the part of the screen the strip covers"; key: "screen_hstart"; lo: 0; hi: 45 }
        SliderCard { glyph: "forward"; title: "Strip ends at"; content: "Right edge of the part of the screen the strip covers"; key: "screen_hend"; lo: 55; hi: 100 }
        SwitchCard { glyph: "sync"; title: "LED 1 is on the right"; content: "Flip the direction of the strip"; key: "screen_reverse" }
        SwitchCard {
            glyph: "sync"; title: "Top strip: LED 1 is on the right"
            content: "Flip the strip above the screen (it follows the top edge of the screen)"; key: "screen_reverse_top"
        }
        SwitchCard {
            glyph: "movie"; title: "Skip black bars"
            content: "Ignore letterbox bars in films and use the picture above them"; key: "screen_blackbars"
        }
        SwitchCard {
            glyph: "dock"; title: "Skip the taskbar"
            content: "Use the picture above the taskbar; fullscreen games and videos use the real bottom"; key: "screen_taskbar"
        }
    }

    SettingGroup {
        title: "Colour"
        SwitchCard {
            glyph: "font"; title: "Tame white text & UI"
            content: "Text, menus and grey UI barely light the strip; big bright scenes, colour and HDR highlights still shine"
            key: "screen_tame_white"
        }
        SliderCard {
            glyph: "speedhigh"; title: "Smoothing"; content: "Softens fast changes (your HyperHDR uses 150 ms)"
            key: "screen_smooth_ms"; lo: 0; hi: 600; scale: 1; fmt: "ms"
        }
        SliderCard {
            glyph: "speedoff"; title: "Steady light"
            content: "Broad, flowing light like the glow behind a TV: colours blend along the strip and glide in time"
            key: "screen_calm"; lo: 0; hi: 100
        }
        SliderCard {
            glyph: "brightness"; title: "Dim dark scenes"; content: "A dark film gives a dark room instead of a grey glow"
            key: "screen_dark"; lo: 0; hi: 100
        }
        SliderCard { glyph: "color"; title: "Saturation"; content: "Make the screen colours richer"; key: "screen_sat"; lo: 50; hi: 200 }
        SliderCard {
            glyph: "brightness"; title: "Gamma"; content: "Lower = brighter shadows (your HyperHDR uses 1.5)"
            key: "screen_gamma"; lo: 100; hi: 240; fmt: "f2"
        }
    }
}
