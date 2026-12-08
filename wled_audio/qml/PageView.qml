// A scrolling page: an optional title and a column of content.
// `fill`: the column is at least as tall as the window, so a child with Layout.fillHeight
// takes the spare room (the home page's spectrum).
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Flickable {
    id: flick
    property string title: ""
    property bool fill: false
    property real spacing: 18
    property real topSpace: title !== "" ? 24 : 12      // less room above a tab's page: the tabs are there
    default property alias content: col.data

    contentWidth: width
    contentHeight: Math.max(height, col.implicitHeight + flick.topSpace + 32)
    clip: true
    boundsBehavior: Flickable.StopAtBounds
    acceptedButtons: Qt.NoButton            // the wheel and the scroll bar scroll; a mouse drag does not
    ScrollBar.vertical: ScrollBar { }

    ColumnLayout {
        id: col
        x: 36
        y: flick.topSpace
        width: flick.width - 72
        height: flick.fill ? flick.contentHeight - flick.topSpace - 32 : implicitHeight
        spacing: flick.spacing
        Head { text: flick.title; visible: flick.title !== "" }
    }
}
