// One icon from Windows' icon font, by name (see Theme.glyphs).
import QtQuick

Text {
    property string name: ""
    text: Theme.glyphs[name] || ""
    color: Theme.text
    font.family: Theme.iconFont
    font.pixelSize: 16
    horizontalAlignment: Text.AlignHCenter
    verticalAlignment: Text.AlignVCenter
}
