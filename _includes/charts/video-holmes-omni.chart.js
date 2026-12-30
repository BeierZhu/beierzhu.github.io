function buildOption(data) {
  var result = data[0];
  var tasks = [
    { key: "sr", label: "SR" },
    { key: "imc", label: "IMC" },
    { key: "tci", label: "TCI" },
    { key: "ta", label: "TA" },
    { key: "mhr", label: "MHR" },
    { key: "par", label: "PAR" },
    { key: "cti", label: "CTI" },
    { key: "overall", label: "Overall" }
  ];
  return {
    title: [
      { text: "Video-Holmes · " + result.model, subtext: "Accuracy (%) ↑" },
      { text: "" }
    ],
    xAxis: {
      type: "category",
      data: tasks.map(function (task) { return task.label; })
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
        return item.name + "<br>Accuracy: " + String(Number(item.value));
      }
    },
    series: [
      {
        name: "Accuracy",
        type: "bar",
        barWidth: "28%",
        data: tasks.map(function (task) { return result[task.key]; }),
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
