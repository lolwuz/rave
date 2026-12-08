// One row of a settings page: icon, title, a one-line explanation, its controls on the right,
// and optionally a longer explanation behind an (i) button. Screen readers hear the row as a
// group named by its title; a KeyCombo or AppSlider in it without its own label takes the title.
import QtQuick
import QtQuick.Layouts

Rectangle {
    id: root
    property string glyph: ""
    property string title: ""
    property string content: ""
    property string info: ""               // the longer explanation, behind the (i) button
    property bool rich: false
    default property alias controls: ctl.data

    Layout.fillWidth: true
    implicitHeight: Math.max(content !== "" ? 70 : 50, texts.implicitHeight + 26, ctl.implicitHeight + 20)
    radius: 10
    color: Theme.cardFill
    border.width: 1
    border.color: Theme.cardEdge

    Accessible.role: Accessible.Grouping
    Accessible.name: title
    Accessible.description: rich ? "" : content

    Component.onCompleted: {
        for (var i = 0; i < ctl.children.length; i++) {
            var c = ctl.children[i]
            if (c.label !== undefined && c.label === "")
                c.label = root.title
        }
    }

    RowLayout {
        anchors { fill: parent; leftMargin: 16; rightMargin: 16 }
        spacing: 16
        Glyph { name: root.glyph; color: Theme.text2; Layout.preferredWidth: 18; Accessible.ignored: true }
        ColumnLayout {
            id: texts
            Layout.fillWidth: true
            spacing: 2
            RowLayout {
                spacing: 8
                Layout.fillWidth: true
                Body { text: root.title; elide: Text.ElideRight; Layout.fillWidth: info.visible ? false : true }
                InfoButton { id: info; topic: root.title; visible: root.info !== "" }
                Item { Layout.fillWidth: true; visible: info.visible }
            }
            Caption {
                text: root.content
                visible: root.content !== ""
                textFormat: root.rich ? Text.RichText : Text.PlainText
                wrapMode: Text.WordWrap
                Layout.fillWidth: true
            }
            Caption {
                text: root.info
                visible: info.checked
                wrapMode: Text.WordWrap
                lineHeight: 1.15
                Layout.fillWidth: true
                Layout.topMargin: 4
            }
        }
        RowLayout { id: ctl; spacing: 8 }
    }
}
