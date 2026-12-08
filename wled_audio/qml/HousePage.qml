// Setup › PC & house lights: the RGB inside the PC (through OpenRGB) and the lights around the
// house (through Home Assistant) play along with the show.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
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
            content: "Runs OpenRGB hidden, in server mode, when it isn't open"; key: "pc_lights_autostart"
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
                Accessible.name: "Home Assistant address"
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
                Accessible.name: "Access token"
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
            content: "How often each light gets a new colour"
            info: "Room lights glide with the song; they can't keep up with the beat. Zigbee, Hue and Z-Wave lights need the smooth pace, Wi-Fi bulbs can go faster."
            KeyCombo { key: "ha_pace"; options: K.paces; implicitWidth: 260 }
        }
        SliderCard {
            glyph: "brightness"; title: "House lights brightness"; content: "How bright the lights around the house play along"
            key: "ha_brightness"; lo: 10; hi: 100
        }
    }
}
