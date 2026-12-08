// A small rounded pill: an optional coloured state dot plus a short text. Hidden while empty.
import QtQuick
import QtQuick.Controls

Rectangle {
    id: root
    property string text: ""
    property string status: "info"      // sync / learning / analysing / seeking / preview / info / idle
    readonly property var dots: ({ sync: "#3fb950", learning: "accent", analysing: "accent", seeking: "#e3a33b",
                                   preview: "#58a6ff", info: "", idle: "#8b8b8b" })
    readonly property string dot: dots[status] === undefined ? "" : dots[status]
    readonly property color dotColor: dot === "accent" ? Theme.accent : (dot === "" ? "transparent" : dot)

    visible: text !== ""
    implicitHeight: 22
    implicitWidth: Math.min(420, label.implicitWidth + 20 + (dot !== "" ? 12 : 0))
    radius: 11
    color: Theme.dark ? Qt.rgba(1, 1, 1, 0.055) : Qt.rgba(1, 1, 1, 0.6)
    border.width: 1
    border.color: Theme.dark ? Qt.rgba(1, 1, 1, 0.086) : Qt.rgba(0, 0, 0, 0.063)

    Rectangle {
        visible: root.dot !== ""
        x: 8; width: 10; height: 10; radius: 5
        anchors.verticalCenter: parent.verticalCenter
        color: Qt.rgba(root.dotColor.r, root.dotColor.g, root.dotColor.b, 0.24)
        Rectangle { anchors.centerIn: parent; width: 6; height: 6; radius: 3; color: root.dotColor }
    }
    Text {
        id: label
        x: root.dot !== "" ? 22 : 10
        width: root.width - x - 9
        anchors.verticalCenter: parent.verticalCenter
        text: root.text
        elide: Text.ElideRight
        font.pixelSize: 12
        color: Theme.dark ? Qt.rgba(1, 1, 1, 0.8) : Qt.rgba(0, 0, 0, 0.75)
    }
    HoverHandler { id: hover }
    ToolTip.visible: hover.hovered && label.truncated
    ToolTip.text: root.text
    ToolTip.delay: 500
}
