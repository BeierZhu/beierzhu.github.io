function buildOption(data) {
  var tasks = [
    { key: "avAlign", label: "AV Align" },
    { key: "comparative", label: "Comparative" },
    { key: "context", label: "Context Und." },
    { key: "eventSeq", label: "Event Seq" },
    { key: "inference", label: "Inference" },
    { key: "reasoning", label: "Reasoning" },
    { key: "s30", label: "30s" },
    { key: "s60", label: "60s" },
    { key: "overall", label: "Overall" }
  ];
  var row = data[0];
  return {
    title: [
      { text: "Daily-Omni · Qwen2.5-Omni-7B", subtext: "Accuracy (%) ↑" },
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
        data: tasks.map(function (task) { return row[task.key]; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Number(params.value)); } }
      }
    ]
  };
}
