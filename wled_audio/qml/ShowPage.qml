// Show: how the light show looks. What drives it (Auto / Style / Effect) sits on Now playing,
// next to what is showing.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    title: "Show"

    Caption {
        text: "Auto, Style or Effect: choose it on Now playing, next to what is showing."
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
    }

    SettingGroup {
        title: "Look"
        SettingCard {
            glyph: "color"; title: "Colours"; content: "One palette for everything, or each song its own"
            KeyCombo { key: "lock_palette"; options: K.palettes }
        }
        SliderCard { glyph: "brightness"; title: "Brightness"; content: "How bright the strip is"; key: "brightness"; lo: 5; hi: 100 }
        SliderCard {
            glyph: "mic"; title: "Sensitivity"; content: "How strongly quiet music reacts"
            key: "sensitivity"; lo: 40; hi: 200; fmt: "x"
        }
        SliderCard { glyph: "speedhigh"; title: "Speed"; content: "How fast the lights and visualizer move"; key: "speed"; lo: 40; hi: 200; fmt: "x" }
    }

    Fold {
        title: "Fine-tune"
        keys: ["smoothness", "saturation", "strobe"]
        SliderCard {
            glyph: "speedhigh"; title: "Smoothness"; content: "Soft lamps or hard LED edges"
            info: "Light eases in and out like stage lamps: every LED comes up over a frame or two and falls off with a short afterglow. Calm styles get slow lamps, EDM and metal stay tight, and the strobe keeps its hard edge. 0 % sends the raw frames."
            key: "smoothness"; lo: 0; hi: 100
        }
        SliderCard { glyph: "contrast"; title: "Colour saturation"; content: "Pastel ↔ vivid"; key: "saturation"; lo: 30; hi: 150 }
        SwitchCard { glyph: "lightning"; title: "Strobe on drops"; content: "Hard white flashes at drops in EDM and metal"; key: "strobe" }
    }
}
