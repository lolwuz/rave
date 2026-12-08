// A titled group of setting cards.
import QtQuick
import QtQuick.Layouts

ColumnLayout {
    id: root
    property string title: ""
    default property alias cards: inner.data
    Layout.fillWidth: true
    spacing: 10
    Text {
        text: root.title
        color: Theme.text
        font.family: Theme.headFont
        font.pixelSize: 20
        font.weight: Font.DemiBold
    }
    ColumnLayout { id: inner; Layout.fillWidth: true; spacing: 3 }
}
