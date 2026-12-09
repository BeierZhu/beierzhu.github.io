
function buildOption(data) {
  return {
    title: [
      { text: "AISHELL-1 · Qwen 音频模型", subtext: "CER (%) ↓" },
      { text: "" }
    ],
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: {
        formatter: function (name) { return name.replace(/-(?=[^-]*$)/, "\n"); }
      }
    },
    yAxis: {
      type: "value",
      min: 0,
      axisLabel: { formatter: function (value) { return String(Number(value)); } }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params) return "";
        var item = Array.isArray(params) ? params[0] : params;
        if (!item || item.value == null) return "";
        return item.name + "<br>CER: " + String(Number(item.value));
      }
    },
    series: [
      {
        name: "CER",
        type: "bar",
        barWidth: "28%",
        data: data.map(function (row) { return row.score; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Number(params.value)); } }
      }
    ]
  };
}
