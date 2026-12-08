// Devices: the audio source, the WLED strips, the PC's own RGB and the lights in Home Assistant.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    title: "Devices"

    SettingGroup {
        title: "Audio"
        SettingCard {
            glyph: "speakers"; title: "Audio source"; content: L.d_audio
            ComboBox {
                implicitWidth: 340
                model: L.d_devices
                currentIndex: L.d_device_index
                onActivated: function(index) { backend.pickAudio(index) }
            }
            AppButton { glyph: "sync"; tip: "Look for audio devices again"; onClicked: backend.reloadAudio() }
        }
    }

    SettingGroup {
        title: "WLED"
        SettingCard {
            glyph: "iot"; title: "WLED devices"; content: "IP address or name; several separated by commas"
            TextField {
                id: hosts
                implicitWidth: 260
                placeholderText: "192.168.1.50, 192.168.1.51"
                property string stored: S.hosts
                onStoredChanged: text = stored
                Component.onCompleted: text = stored
                onAccepted: backend.connectWled(text)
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
                    ToolTip.visible: hovered && !popup.visible
                    ToolTip.text: "Music: where this strip hangs in the show"
                    ToolTip.delay: 500
                }
                ComboBox {                               // Screen mode: which edge of the screen it follows
                    implicitWidth: 180
                    model: K.edges
                    currentIndex: strip.s ? strip.s.edge : 0
                    onActivated: function(index) { backend.setStripEdge(strip.s.host, index) }
                    ToolTip.visible: hovered && !popup.visible
                    ToolTip.text: "Screen: the edge of the screen this strip sits at. Left and right run from the top of the screen down."
                    ToolTip.delay: 500
                }
                CheckBox {
                    text: "Mirrored"
                    checked: strip.s ? strip.s.mirror : false
                    onToggled: backend.setStripMirror(strip.s.host, checked)
                    ToolTip.visible: hovered
                    ToolTip.text: "The strip is mounted the other way round: LED 1 at the far end"
                    ToolTip.delay: 500
                }
            }
        }
        SwitchCard { glyph: "play"; title: "Stream to WLED"; content: "Send the light show to the strip"; key: "streaming" }
        SwitchCard {
            glyph: "brightness"; title: "Use the white LEDs (RGBW strips)"
            content: "Whites and blinders come from the white LEDs. Set WLED's auto-white to None; up to 367 LEDs"
            key: "rgbw_white"
        }
    }

    // the RGB inside the PC (graphics card, motherboard, ARGB fans, RAM) through OpenRGB
    SettingGroup {
        title: "PC lighting"
        SettingCard {
            glyph: "game"; title: "PC RGB"; content: L.d_pc
            KeyCombo { key: "pc_lights"; options: K.follow; implicitWidth: 230 }
        }
        SliderCard {
            glyph: "brightness"; title: "PC RGB brightness"; content: "How bright the PC lighting plays along"
            key: "pc_lights_brightness"; lo: 10; hi: 100
        }
        SwitchCard {
            glyph: "power"; title: "Start OpenRGB automatically"
            content: "Runs OpenRGB hidden in server mode when it isn't open"; key: "pc_lights_autostart"
        }
    }

    // the lights around the house (Hue, IKEA, WiZ...) through Home Assistant
    SettingGroup {
        title: "Home Assistant"
        SettingCard {
            glyph: "home"; title: "Home Assistant"; content: "Its address; port 8123 unless you give another"
            TextField {
                id: haUrl
                implicitWidth: 300
                placeholderText: "http://homeassistant.local:8123"
                Component.onCompleted: text = S.ha_url
                onAccepted: backend.haConnect(haUrl.text, haToken.text)
            }
        }
        SettingCard {
            glyph: "fingerprint"; title: "Access token"; content: "Create one in Home Assistant under your profile → Security"
            TextField {
                id: haToken
                implicitWidth: 300
                echoMode: TextInput.Password
                placeholderText: "Long-lived access token"
                Component.onCompleted: text = S.ha_token
                onAccepted: backend.haConnect(haUrl.text, haToken.text)
            }
            AppButton {
                glyph: "link"; text: "Get one"
                tip: "Opens your Home Assistant profile: Security → Long-lived access tokens → Create token"
                onClicked: backend.haTokenPage(haUrl.text)
            }
            AppButton { primary: true; text: "Connect"; onClicked: backend.haConnect(haUrl.text, haToken.text) }
        }
        SettingCard {
            glyph: "contrast"; title: "House lights"; content: L.d_ha
            KeyCombo { key: "ha_lights"; options: K.follow; implicitWidth: 230 }
            AppButton { glyph: "checkbox"; text: "Choose lights"; onClicked: backend.haChoose() }
        }
        SettingCard {
            glyph: "speedhigh"; title: "Pace"
            content: "How often each light gets a new colour. Room lights glide with the song; they can't keep up with the beat"
            KeyCombo { key: "ha_pace"; options: K.paces; implicitWidth: 260 }
        }
        SliderCard {
            glyph: "brightness"; title: "House lights brightness"; content: "How bright the lights around the house play along"
            key: "ha_brightness"; lo: 10; hi: 100
        }
    }
}
