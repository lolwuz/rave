// A frosted glass panel with an optional title; its children stack in a column.
import QtQuick
import QtQuick.Layouts
import Rave

Item {
    id: root
    property string title: ""
    property real spacing: 8
    default property alias content: col.data

    implicitHeight: col.implicitHeight + 36
    implicitWidth: col.implicitWidth + 44
    Layout.fillWidth: true

    Glass { anchors.fill: parent }
    ColumnLayout {
        id: col
        anchors { fill: parent; leftMargin: 22; rightMargin: 22; topMargin: 18; bottomMargin: 18 }
        spacing: root.spacing
        Strong { text: root.title; visible: root.title !== "" }
    }
}
