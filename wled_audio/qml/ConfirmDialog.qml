// "Are you sure?" with OK and Cancel.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Dialog {
    id: root
    property string text: ""
    property var action: null
    anchors.centerIn: Overlay.overlay
    modal: true
    width: 440
    footer: Item {
        implicitHeight: 68
        Rectangle { width: parent.width; height: 1; color: Theme.line }
        RowLayout {
            anchors { fill: parent; leftMargin: 24; rightMargin: 24 }
            spacing: 8
            AppButton { primary: true; text: "OK"; Layout.fillWidth: true; Layout.preferredWidth: 1; onClicked: root.accept() }
            AppButton { text: "Cancel"; Layout.fillWidth: true; Layout.preferredWidth: 1; onClicked: root.reject() }
        }
    }
    onAccepted: if (action) action()
    function ask(title, text, action) {
        root.title = title
        root.text = text
        root.action = action
        open()
    }
    Body { text: root.text; wrapMode: Text.WordWrap; width: root.availableWidth }
}
