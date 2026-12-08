// Colours, fonts and number formats for every page. Light / dark follows Windows; the
// accent colour is the one from Windows' settings (Main.qml sets it from Python).
pragma Singleton
import QtQuick

QtObject {
    property bool dark: Qt.styleHints.colorScheme !== Qt.Light
    property color accent: "#0078d4"
    property string iconFont: "Segoe Fluent Icons"
    readonly property string headFont: "Space Grotesk"
    readonly property string numFont: "Geist Mono"

    // the accent as a button fill: lighter on a dark window, the way Windows does it
    readonly property color accentFill: dark
        ? Qt.hsla(accent.hslHue, accent.hslSaturation * 0.92, Math.max(accent.hslLightness, 0.66), 1) : accent
    readonly property color onAccent: dark ? "#000000" : "#ffffff"

    readonly property color bg: dark ? "#202020" : "#f3f3f3"            // window, navigation
    readonly property color panel: dark ? "#272727" : "#f9f9f9"         // the page area
    readonly property color panelEdge: dark ? Qt.rgba(0, 0, 0, 0.35) : Qt.rgba(0, 0, 0, 0.07)
    readonly property color text: dark ? "#ffffff" : Qt.rgba(0, 0, 0, 0.9)
    readonly property color text2: dark ? "#d0d0d0" : "#606060"
    readonly property color text3: dark ? Qt.rgba(1, 1, 1, 0.47) : Qt.rgba(0, 0, 0, 0.47)
    readonly property color line: dark ? Qt.rgba(1, 1, 1, 0.09) : Qt.rgba(0, 0, 0, 0.08)
    readonly property color cardFill: dark ? Qt.rgba(1, 1, 1, 0.051) : Qt.rgba(1, 1, 1, 0.67)
    readonly property color cardEdge: dark ? Qt.rgba(0, 0, 0, 0.2) : Qt.rgba(0, 0, 0, 0.075)
    readonly property color hover: dark ? Qt.rgba(1, 1, 1, 0.06) : Qt.rgba(0, 0, 0, 0.04)
    readonly property color pressed: dark ? Qt.rgba(1, 1, 1, 0.03) : Qt.rgba(0, 0, 0, 0.025)

    function ink(a) { return dark ? Qt.rgba(1, 1, 1, a) : Qt.rgba(0, 0, 0, a) }

    // how a slider's value reads
    function fmt(kind, v) {
        switch (kind) {
        case "pct": return Math.round(v * 100) + "%"
        case "x": return v.toFixed(1) + "×"
        case "ms": return Math.round(v) + " ms"
        case "sms": return (Math.round(v) >= 0 ? "+" : "") + Math.round(v) + " ms"
        case "f2": return v.toFixed(2)
        }
        return String(v)
    }

    // icons: glyphs of Windows' own icon font
    readonly property var glyphs: ({
        home: "\uE80F", view: "\uE890", color: "\uE790", game: "\uE7FC", play: "\uE768", video: "\uE714",
        speakers: "\uE7F5", setting: "\uE713", sync: "\uE895", search: "\uE721", download: "\uE896",
        "delete": "\uE74D", link: "\uE71B", info: "\uE946", globe: "\uE774", headphone: "\uE7F6", mic: "\uE720",
        robot: "\uE99A", music: "\uEC4F", tiles: "\uECA5", brightness: "\uE706", library: "\uE8F1",
        education: "\uE7BE", pause: "\uE769", power: "\uE7E8", minimize: "\uE921", font: "\uE8D2",
        movie: "\uE8B2", zoom: "\uE71E", back: "\uE72B", forward: "\uE72A", fitpage: "\uE9A6",
        fingerprint: "\uE928", connect: "\uE703", iot: "\uF22C", align: "\uE8E3", dock: "\uE90E",
        lightning: "\uE945", speedhigh: "\uEC4A", speedoff: "\uEC48", contrast: "\uE7A1", checkbox: "\uE73A",
        fullscreen: "\uE740", brush: "\uE771", menu: "\uE700", ok: "\uE930", warn: "\uE7BA", error: "\uEA39",
        close: "\uE711", bulb: "\uEA80", keyboard: "\uE765"
    })
}
