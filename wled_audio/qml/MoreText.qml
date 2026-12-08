// A short line with a "More" button that opens the full explanation under it.
import QtQuick
import QtQuick.Layouts

ColumnLayout {
    id: root
    property string text: ""               // always shown
    property string more: ""               // shown after "More"
    property string topic: "this"
    spacing: 6
    Layout.fillWidth: true

    RowLayout {
        spacing: 8
        Layout.fillWidth: true
        Body { text: root.text; visible: root.text !== ""; color: Theme.text2; wrapMode: Text.WordWrap; Layout.fillWidth: true }
        InfoButton { id: btn; topic: root.topic; visible: root.more !== ""; Layout.alignment: Qt.AlignTop }
    }
    Caption {
        visible: btn.checked
        text: root.more
        wrapMode: Text.WordWrap
        lineHeight: 1.15
        Layout.fillWidth: true
    }
}
