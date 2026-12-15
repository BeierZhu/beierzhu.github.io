function buildOption(data) {
  var result = data[0];
  var metrics = [
    { key: "accuracy", label: "Accuracy" },
    { key: "waf", label: "WAF" }
  ];
  return {
    title: [
      { text: "MER 2024 · " + result.model, subtext: "MER-NOISE · Score (%) ↑" },
      { text: "" }
    ],
    xAxis: {
      type: "category",
      data: metrics.map(function (metric) { return metric.label; })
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
        return item.name + ": " + String(Number(item.value));
      }
    },
    series: [
      {
        name: "Score",
        type: "bar",
        barWidth: "28%",
        data: metrics.map(function (metric) { return result[metric.key]; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return String(Number(params.value)); }
        }
      }
    ]
  };
}
