// Setup › Strips & audio: what RAVE listens to, and the WLED strips it plays on.
// Sending on or off is the selector at the top of the window (Off).
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {

    SettingGroup {
        title: "Audio"
        SettingCard {
            glyph: "speakers"; title: "Audio source"; content: L.d_audio
            ComboBox {
                implicitWidth: 340
                model: L.d_devices
                currentIndex: L.d_device_index
                onActivated: function(index) { backend.pickAudio(index) }
                Accessible.name: "Audio source"
            }
            AppButton { glyph: "sync"; tip: "Look for audio devices again"; onClicked: backend.reloadAudio() }
        }
    }

    SettingGroup {
        title: "WLED"
        SettingCard {
            glyph: "iot"; title: "WLED devices"; content: "IP address or name; separate several with commas"
            TextField {
                id: hosts
                implicitWidth: 260
                placeholderText: "192.168.1.50, 192.168.1.51"
                property string stored: S.hosts
                onStoredChanged: text = stored
                Component.onCompleted: text = stored
                onAccepted: backend.connectWled(text)
                Accessible.name: "WLED devices"
            }
            AppButton { primary: true; text: "Connect"; onClicked: backend.connectWled(hosts.text) }
            AppButton {
                glyph: "search"
                text: L.d_finding ? "Searching…" : "Find WLEDs"
                enabled: !L.d_finding
                onClicked: backend.findWleds()
            }
        }
        SettingCard { glyph: "connect"; title: "Status"; content: L.d_wled; rich: true }
        // where each strip hangs: floor (bottom), truss (top) or a mirror of the floor
        Repeater {
            model: 4
            delegate: SettingCard {
                id: strip
                required property int index
                readonly property var s: index < L.d_strips.length ? L.d_strips[index] : null
                visible: s !== null
                glyph: "align"
                title: s ? s.title : ""
                content: s ? s.content : ""
                ComboBox {
                    implicitWidth: 230
                    model: K.positions
                    currentIndex: strip.s ? strip.s.pos : 0
                    onActivated: function(index) { backend.setStripPosition(strip.s.host, index) }
                    Accessible.name: "Where it hangs in the music show"
                    Accessible.description: ToolTip.text
                    ToolTip.visible: (hovered || visualFocus) && !popup.visible
                    ToolTip.text: "Music: where this strip hangs in the show"
                    ToolTip.delay: 500
                }
                ComboBox {                               // Screen mode: which edge of the screen it follows
                    implicitWidth: 180
                    model: K.edges
                    currentIndex: strip.s ? strip.s.edge : 0
                    onActivated: function(index) { backend.setStripEdge(strip.s.host, index) }
                    Accessible.name: "Screen edge"
                    Accessible.description: ToolTip.text
                    ToolTip.visible: (hovered || visualFocus) && !popup.visible
                    ToolTip.text: "Screen: the edge of the screen this strip sits at. Left and right run from the top of the screen down."
                    ToolTip.delay: 500
                }
                CheckBox {
                    text: "Mirrored"
                    checked: strip.s ? strip.s.mirror : false
                    onToggled: backend.setStripMirror(strip.s.host, checked)
                    Accessible.description: ToolTip.text
                    ToolTip.visible: hovered || visualFocus
                    ToolTip.text: "The strip is mounted the other way round: LED 1 at the far end"
                    ToolTip.delay: 500
                }
            }
        }
        SwitchCard {
            glyph: "brightness"; title: "Use the white LEDs (RGBW strips)"
            content: "Whites and blinders come from the white LEDs"
            info: "Set WLED's auto-white to None. Works for strips of up to 367 LEDs."
            key: "rgbw_white"
        }
    }
}
