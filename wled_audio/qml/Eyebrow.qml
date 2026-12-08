// A section label: small capitals in the mono font, like the print on a piece of stage gear.
import QtQuick

Text {
    color: Theme.text3
    font.family: Theme.numFont
    font.pixelSize: Theme.fs(11)
    font.capitalization: Font.AllUppercase
    font.letterSpacing: 1.3
    textFormat: Text.PlainText
    Accessible.role: Accessible.Heading
    Accessible.name: text
}
