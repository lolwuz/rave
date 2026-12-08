// A push button, with an optional icon. `primary` fills it with the accent colour.
import QtQuick
import QtQuick.Controls
import QtQuick.Templates as T

T.Button {
    id: b
    property bool primary: false
    property string glyph: ""
    property string tip: ""

    implicitHeight: 32
    implicitWidth: Math.max(row.implicitWidth + 24, 56)
    hoverEnabled: true
    opacity: enabled ? 1 : 0.45

    readonly property color ink: primary ? Theme.onAccent : Theme.text

    background: Rectangle {
        radius: 5
        color: b.primary ? (b.down ? Qt.darker(Theme.accentFill, 1.18) : b.hovered ? Qt.lighter(Theme.accentFill, 1.06) : Theme.accentFill)
                         : (b.down ? Theme.pressed : b.hovered ? Theme.ink(0.09) : Theme.ink(0.06))
        border.width: b.primary ? 0 : 1
        border.color: Theme.line
    }
    contentItem: Item {
        Row {
            id: row
            anchors.centerIn: parent
            spacing: 8
            Text {
                visible: b.glyph !== ""
                text: Theme.glyphs[b.glyph] || ""
                font.family: Theme.iconFont
                font.pixelSize: 16
                color: b.ink
                anchors.verticalCenter: parent.verticalCenter
            }
            Text {
                visible: b.text !== ""
                text: b.text
                font.pixelSize: 14
                color: b.ink
                opacity: b.down ? 0.75 : 1
                anchors.verticalCenter: parent.verticalCenter
            }
        }
    }
    ToolTip.visible: hovered && tip !== ""
    ToolTip.text: tip
    ToolTip.delay: 500
}
