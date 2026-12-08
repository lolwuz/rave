// A push button, with an optional icon. `primary` fills it with the accent colour and lets it glow.
import QtQuick
import QtQuick.Controls
import QtQuick.Effects
import QtQuick.Templates as T

T.Button {
    id: b
    property bool primary: false
    property string glyph: ""
    property string tip: ""

    implicitHeight: 34
    implicitWidth: Math.max(row.implicitWidth + 24, 56)
    hoverEnabled: true
    opacity: enabled ? 1 : 0.45

    readonly property color ink: primary ? Theme.accentInk : Theme.text

    background: Item {
        RectangularShadow {
            visible: b.primary && b.enabled
            anchors.fill: parent
            radius: 8
            blur: b.hovered ? 22 : 16
            color: Theme.glow(b.hovered ? 0.5 : 0.33)
            Behavior on blur { NumberAnimation { duration: 120 } }
        }
        Rectangle {
            anchors.fill: parent
            radius: 8
            color: b.primary ? (b.down ? Qt.darker(Theme.accentFill, 1.18) : b.hovered ? Qt.lighter(Theme.accentFill, 1.06) : Theme.accentFill)
                             : (b.down ? "#16161c" : b.hovered ? "#22222b" : Theme.raised)
            border.width: b.primary ? 0 : 1
            border.color: Qt.rgba(1, 1, 1, 0.08)
        }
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
                font.weight: b.primary ? Font.DemiBold : Font.Normal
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
