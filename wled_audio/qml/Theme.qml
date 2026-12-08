// Colours, fonts and number formats for every page: the Stage look.
// The window stays near-black, like a stage at night; colour comes only from the light. The
// accent follows the song's palette (Main.qml binds it to L.accent) and glides to a new song.
pragma Singleton
import QtQuick

QtObject {
    readonly property bool dark: true
    property color accent: "#ff4f9a"
    Behavior on accent { ColorAnimation { duration: 700 } }
    property string iconFont: "Segoe Fluent Icons"
    readonly property string headFont: "Space Grotesk"
    readonly property string numFont: "Geist Mono"
    // Windows' text size (Settings > Accessibility > Text size); Main.qml sets it from K.textScale
    property real textScale: 1.0
    function fs(px) { return Math.round(px * textScale) }

    readonly property color accentFill: accent
    readonly property color accentInk: "#0c0610"
    function glow(a) { return Qt.rgba(accent.r, accent.g, accent.b, a) }

    readonly property color bg: "#08080b"                 // window, navigation
    readonly property color panel: "#0b0b0f"              // the page area
    readonly property color panelEdge: Qt.rgba(1, 1, 1, 0.04)
    readonly property color text: "#f2f2f5"
    readonly property color text2: "#a8a8b3"
    readonly property color text3: "#8b8b96"              // labels; still 4.5:1 on a card
    readonly property color line: Qt.rgba(1, 1, 1, 0.07)
    readonly property color cardFill: "#111116"
    readonly property color cardEdge: Qt.rgba(1, 1, 1, 0.06)
    readonly property color raised: "#1a1a21"             // buttons, tiles on a card
    readonly property color ledOff: "#1d1d24"             // an LED segment that is not lit
    readonly property color hover: Qt.rgba(1, 1, 1, 0.05)
    readonly property color pressed: Qt.rgba(1, 1, 1, 0.025)

    function ink(a) { return Qt.rgba(1, 1, 1, a) }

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
