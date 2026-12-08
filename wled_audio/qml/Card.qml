// A dark panel with an optional label; its children stack in a column.
import QtQuick
import QtQuick.Layouts

Item {
    id: root
    property string title: ""
    property real spacing: 8
    default property alias content: col.data

    implicitHeight: col.implicitHeight + 36
    implicitWidth: col.implicitWidth + 44
    Layout.fillWidth: true
    Accessible.role: Accessible.Grouping
    Accessible.name: title

    Rectangle {
        anchors.fill: parent
        radius: 12
        color: Theme.cardFill
        border.width: 1
        border.color: Theme.cardEdge
    }
    ColumnLayout {
        id: col
        anchors { fill: parent; leftMargin: 22; rightMargin: 22; topMargin: 18; bottomMargin: 18 }
        spacing: root.spacing
        Eyebrow { text: root.title; visible: root.title !== "" }
    }
}
