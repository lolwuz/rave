// A heading in Space Grotesk (genre, BPM, effect name, page titles).
import QtQuick

Text {
    color: Theme.text
    font.family: Theme.headFont
    font.pixelSize: Theme.fs(28)
    font.weight: Font.Medium
    font.letterSpacing: -0.2
    textFormat: Text.PlainText
    Accessible.role: Accessible.Heading
    Accessible.name: text
}
