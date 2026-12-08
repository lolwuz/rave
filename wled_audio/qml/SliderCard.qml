// A setting card with a slider for one number in the settings (S[key]).
// The slider counts in whole steps from lo to hi; the setting is steps * scale.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

SettingCard {
    id: root
    property string key: ""
    property real lo: 0
    property real hi: 100
    property real scale: 0.01
    property string fmt: "pct"

    Body {
        text: Theme.fmt(root.fmt, sl.value * root.scale)
        horizontalAlignment: Text.AlignRight
        Layout.preferredWidth: 60
    }
    AppSlider {
        id: sl
        from: root.lo
        to: root.hi
        stepSize: 1
        Layout.preferredWidth: 240
        value: Math.round((S[root.key] || 0) / root.scale)
        onMoved: S[root.key] = value * root.scale
    }
}
