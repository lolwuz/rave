// A section that opens and closes, for settings that are set once or rarely. Closed, it still
// says when one of its settings is not at its default (a lit dot, "Changed", and Reset), so a
// changed setting can never hide. `boxed`: drawn as a card (on pages made of cards).
// keys: the settings inside (S keys), for the dot and Reset.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Templates as T

Item {
    id: root
    property string title: ""
    property var keys: []
    property bool open: false
    property bool boxed: false
    default property alias content: body.data

    function same(a, b) {
        if (typeof a === "number" && typeof b === "number")
            return Math.abs(a - b) <= 1e-4 * Math.max(1, Math.abs(b))
        return a === b
    }
    readonly property bool changed: {
        for (var i = 0; i < keys.length; i++) {
            var d = K.defaults[keys[i]]
            if (d !== undefined && !same(S[keys[i]], d))
                return true
        }
        return false
    }

    Layout.fillWidth: true
    implicitHeight: col.implicitHeight + (boxed ? 28 : 0)
    implicitWidth: col.implicitWidth + (boxed ? 44 : 0)

    Rectangle {
        visible: root.boxed
        anchors.fill: parent
        radius: 12
        color: Theme.cardFill
        border.width: 1
        border.color: Theme.cardEdge
    }
    ColumnLayout {
        id: col
        anchors { fill: parent; leftMargin: root.boxed ? 22 : 0; rightMargin: root.boxed ? 22 : 0
                  topMargin: root.boxed ? 14 : 0; bottomMargin: root.boxed ? 14 : 0 }
        spacing: 10

        RowLayout {
            spacing: 10
            Layout.fillWidth: true
            T.AbstractButton {
                id: head
                Layout.fillWidth: true
                implicitHeight: Math.max(34, title.implicitHeight + 10)
                hoverEnabled: true
                focusPolicy: Qt.StrongFocus
                onClicked: root.open = !root.open
                Keys.onReturnPressed: clicked()
                Keys.onEnterPressed: clicked()
                Accessible.role: Accessible.Button
                Accessible.name: root.title
                Accessible.description: (root.open ? "Open" : "Closed") + (root.changed ? ", some settings changed" : "")

                background: Rectangle {
                    radius: 8
                    color: head.hovered ? Theme.hover : "transparent"
                    FocusRing { target: head }
                }
                contentItem: RowLayout {
                    spacing: 10
                    Text {
                        text: root.open ? "\uE70D" : "\uE76C"            // chevron down / right
                        font.family: Theme.iconFont
                        font.pixelSize: 12
                        color: Theme.text2
                        Layout.preferredWidth: 14
                    }
                    Text {
                        id: title
                        text: root.title
                        color: Theme.text
                        font.family: root.boxed ? Theme.numFont : Theme.headFont
                        font.pixelSize: root.boxed ? Theme.fs(11) : Theme.fs(20)
                        font.weight: root.boxed ? Font.Normal : Font.DemiBold
                        font.capitalization: root.boxed ? Font.AllUppercase : Font.MixedCase
                        font.letterSpacing: root.boxed ? 1.3 : 0
                    }
                    Led { visible: root.changed; width: 6; height: 6; Layout.leftMargin: 4 }
                    Caption { visible: root.changed; text: "Changed" }
                    Item { Layout.fillWidth: true }
                }
                leftPadding: 6
                rightPadding: 6
            }
            AppButton {
                visible: root.changed
                text: "Reset"
                tip: "Put these settings back to their defaults"
                onClicked: backend.resetSettings(root.keys)
            }
        }
        ColumnLayout {
            id: body
            visible: root.open
            spacing: root.boxed ? 10 : 3
            Layout.fillWidth: true
        }
    }
}
