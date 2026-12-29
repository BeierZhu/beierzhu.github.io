function buildOption(data) {
  var languages = [
    { key: "zh", label: "中文 FLEURS" },
    { key: "en", label: "English FLEURS" }
  ];
  var colors = ["#FFA05C", "#FF7018"];
  return {
    title: [
      { text: "FLEURS · Qwen 音频模型", subtext: "CER (%) ↓" },
      { text: "" }
    ],
    legend: { show: true, data: languages.map(function (language) { return language.label; }) },
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: { formatter: function (name) { return name.replace(/-(?=[^-]*$)/, "\n"); } }
    },
    yAxis: {
      type: "value",
      min: 0,
      axisLabel: { formatter: function (value) { return String(Number(value)); } }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params || !params.length) return "";
        return params[0].name + params.map(function (item) {
          return "<br>" + item.seriesName + ": " + String(Number(item.value)) + "%";
        }).join("");
      }
    },
    series: languages.map(function (language, index) {
      return {
        name: language.label,
        type: "bar",
        data: data.map(function (row) { return row[language.key]; }),
        itemStyle: { color: colors[index], borderRadius: [3, 3, 0, 0] },
        label: { show: true, position: "top", formatter: function (params) { return String(Number(params.value)); } }
      };
    })
  };
}
