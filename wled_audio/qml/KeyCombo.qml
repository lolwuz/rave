// A drop-down for one setting (S[key]) that holds one of options' keys. options: [{key, text}].
// Without a key it only reports: set `value`, and handle `chosen(key)`.
import QtQuick
import QtQuick.Controls

ComboBox {
    id: root
    property string key: ""
    property var options: []
    property var value: key !== "" ? S[key] : undefined
    property int fallback: 0
    property string label: ""             // what it sets, for screen readers
    Accessible.name: label
    signal chosen(var key)

    model: options
    textRole: "text"
    valueRole: "key"
    implicitWidth: 240

    function sync() {
        var i = -1
        for (var k = 0; k < options.length; k++)
            if (options[k].key === value) { i = k; break }
        if (i < 0)
            i = fallback
        if (currentIndex !== i)
            currentIndex = i
    }
    onValueChanged: sync()
    onOptionsChanged: sync()
    Component.onCompleted: sync()
    onActivated: function(index) {
        var k = options[index].key
        if (key !== "")
            S[key] = k
        chosen(k)
    }
}
