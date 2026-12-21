function buildOption(data) {
  return {
    title: [
      { text: "MMBench · 五个模型", subtext: "Accuracy (%) ↑" },
      { text: "" }
    ],
    legend: {
      show: true,
      data: ["Accuracy", "CircularEval Accuracy"]
    },
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: {
        formatter: function (name) { return name.replace(/^Qwen-?/, "Qwen\n"); }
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
        if (!params || !params.length) return "";
        return params[0].name + params.map(function (item) {
          return "<br>" + item.seriesName + ": " + Number(item.value).toFixed(2);
        }).join("");
      }
    },
    series: [
      {
        name: "Accuracy",
        type: "bar",
        data: data.map(function (row) { return row.accuracy; }),
        itemStyle: { color: "#FFCBA4", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return Number(params.value).toFixed(2); }
        }
      },
      {
        name: "CircularEval Accuracy",
        type: "bar",
        data: data.map(function (row) { return row.circularEval; }),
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
