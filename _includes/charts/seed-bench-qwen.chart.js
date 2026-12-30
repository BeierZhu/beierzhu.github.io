function buildOption(data) {
  return {
    title: [
      { text: "SEED-Bench · 五个模型", subtext: "Accuracy (%) ↑" },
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
      max: 100,
      axisLabel: { formatter: function (value) { return String(Number(value)); } }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params) return "";
        var item = Array.isArray(params) ? params[0] : params;
        if (!item || item.value == null) return "";
        return item.name + "<br>Accuracy: " + Number(item.value).toFixed(2);
      }
    },
    series: [
      {
        name: "Accuracy",
        type: "bar",
        barWidth: "28%",
        data: data.map(function (row) { return row.accuracy; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return Number(params.value).toFixed(2); }
        }
      }
    ]
  };
}
