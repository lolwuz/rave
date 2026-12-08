// A setting card with an on / off switch for one setting (S[key]).
import QtQuick
import QtQuick.Controls

SettingCard {
    id: root
    property string key: ""
    Caption { text: sw.checked ? "On" : "Off"; Accessible.ignored: true }
    Switch {
        id: sw
        checked: !!S[root.key]
        onToggled: S[root.key] = checked
        Accessible.name: root.title
    }
}
