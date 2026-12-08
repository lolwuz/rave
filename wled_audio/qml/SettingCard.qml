// One row of a settings page: icon, title, a line of explanation, and its controls on the right.
import QtQuick
import QtQuick.Layouts

Rectangle {
    id: root
    property string glyph: ""
    property string title: ""
    property string content: ""
    property bool rich: false
    default property alias controls: ctl.data

    Layout.fillWidth: true
    implicitHeight: Math.max(content !== "" ? 70 : 50, texts.implicitHeight + 26, ctl.implicitHeight + 20)
    radius: 10
    color: Theme.cardFill
    border.width: 1
    border.color: Theme.cardEdge

    RowLayout {
        anchors { fill: parent; leftMargin: 16; rightMargin: 16 }
        spacing: 16
        Glyph { name: root.glyph; Layout.preferredWidth: 18 }
        ColumnLayout {
            id: texts
            Layout.fillWidth: true
            spacing: 2
            Body { text: root.title; Layout.fillWidth: true; elide: Text.ElideRight }
            Caption {
                text: root.content
                visible: root.content !== ""
                color: Theme.text2
                textFormat: root.rich ? Text.RichText : Text.PlainText
                wrapMode: Text.WordWrap
                Layout.fillWidth: true
            }
        }
        RowLayout { id: ctl; spacing: 8 }
    }
}
