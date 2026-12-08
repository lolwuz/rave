// Lights: what drives the show, and how it looks.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    title: "Lights"

    SettingGroup {
        title: "Show"
        SettingCard {
            glyph: "robot"; title: "What drives the lights"; content: K.modeHints[S.mode] || ""
            Segmented { options: K.modes; current: S.mode; onPicked: function(key) { S.mode = key } }
        }
        SettingCard {
            glyph: "music"; title: "Style"; content: "Used in Style mode"
            KeyCombo { key: "lock_genre"; options: K.genres; enabled: S.mode === "genre" }
        }
        SettingCard {
            glyph: "tiles"; title: "Effect"; content: "Used in Effect mode"
            KeyCombo { key: "lock_effect"; options: K.effects; enabled: S.mode === "effect" }
        }
        SettingCard {
            glyph: "color"; title: "Colours"; content: "Fix one palette for everything, or let each song choose"
            KeyCombo { key: "lock_palette"; options: K.palettes }
        }
    }

    SettingGroup {
        title: "Look"
        SliderCard { glyph: "brightness"; title: "Brightness"; content: "Overall brightness of the strip"; key: "brightness"; lo: 5; hi: 100 }
        SliderCard { glyph: "mic"; title: "Sensitivity"; content: "How strongly quiet music reacts"; key: "sensitivity"; lo: 40; hi: 200; fmt: "x" }
        SliderCard { glyph: "speedhigh"; title: "Speed"; content: "Movement speed of effects"; key: "speed"; lo: 40; hi: 200; fmt: "x" }
        SliderCard {
            glyph: "speedhigh"; title: "Smoothness"
            content: "Light eases in and out like stage lamps (music); 0 % = hard LED edges"
            key: "smoothness"; lo: 0; hi: 100
        }
        SliderCard { glyph: "contrast"; title: "Colour saturation"; content: "Pastel ↔ vivid"; key: "saturation"; lo: 30; hi: 150 }
        SwitchCard { glyph: "lightning"; title: "Strobe on drops"; content: "Hard white flashes at drops in EDM and metal"; key: "strobe" }
    }
}
