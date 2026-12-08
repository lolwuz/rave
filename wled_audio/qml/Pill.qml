// A small rounded pill: an optional coloured state dot plus a short text. Hidden while empty.
import QtQuick
import QtQuick.Controls

Rectangle {
    id: root
    property string text: ""
    property string status: "info"      // sync / learning / analysing / seeking / preview / info / idle
    readonly property var dots: ({ sync: "accent", learning: "accent", analysing: "accent", seeking: "#e3a33b",
                                   preview: "#58a6ff", info: "", idle: "#8b8b8b" })
    readonly property string dot: dots[status] === undefined ? "" : dots[status]
    readonly property color dotColor: dot === "accent" ? Theme.accent : (dot === "" ? "transparent" : dot)

    visible: text !== ""
    Accessible.role: Accessible.StaticText
    Accessible.name: text
    implicitHeight: 22
    implicitWidth: Math.min(420, label.implicitWidth + 20 + (dot !== "" ? 12 : 0))
    radius: 11
    color: root.dot === "accent" ? Theme.glow(0.12) : "transparent"
    border.width: 1
    border.color: root.dot === "accent" ? "transparent" : Qt.rgba(1, 1, 1, 0.12)

    Led {
        visible: root.dot !== ""
        x: 10; width: 6; height: 6
        anchors.verticalCenter: parent.verticalCenter
        color: root.dotColor
    }
    Text {
        id: label
        x: root.dot !== "" ? 22 : 10
        width: root.width - x - 9
        anchors.verticalCenter: parent.verticalCenter
        text: root.text
        elide: Text.ElideRight
        font.pixelSize: Theme.fs(12)
        color: Qt.rgba(1, 1, 1, 0.8)
    }
    HoverHandler { id: hover }
    ToolTip.visible: hover.hovered && label.truncated
    ToolTip.text: root.text
    ToolTip.delay: 500
}
