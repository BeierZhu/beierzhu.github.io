
function buildOption(data) {
  var tasks = [
    { key: "perception", label: "Perception" },
    { key: "reasoning", label: "Reasoning" },
    { key: "avg", label: "Overall" }
  ];
  var colors = ["#FFCBA4", "#FFA05C", "#FF7018"];
  return {
    title: [
      { text: "MMSU · Qwen 音频模型", subtext: "Accuracy (%) ↑" },
      { text: "" }
    ],
    legend: { show: true, data: data.map(function (row) { return row.model; }) },
    xAxis: {
      type: "category",
      data: tasks.map(function (task) { return task.label; }),
      axisLabel: { formatter: function (name) { return name.replace(" ", "\n"); } }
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
          return "<br>" + item.seriesName + ": " + String(Number(item.value));
        }).join("");
      }
    },
    series: data.map(function (row, index) {
      return {
        name: row.model,
        type: "bar",
        data: tasks.map(function (task) { return row[task.key]; }),
        itemStyle: { color: colors[index], borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Number(params.value)); } }
      };
    })
  };
}
