function buildOption(data) {
  function displayScore(value) {
    var row = data.find(function (item) { return item.score === Number(value); });
    return row ? row.scoreDisplay : String(Number(value));
  }

  return {
    title: [
      { text: "MME · 五个模型的 Score 对比", subtext: "汇总分数，按原始精度显示" },
      { text: "模型顺序及分数按用户提供的数据排列" }
    ],
    xAxis: {
      type: "category",
      data: data.map(function (row) { return row.model; }),
      axisLabel: {
        onZero: false,
        inside: false,
        rotate: 20
      },
      axisTick: { onZero: false, inside: false }
    },
    yAxis: {
      type: "value",
      min: 0,
      max: 2500,
      axisLabel: { formatter: function (value) { return String(Number(value)); } }
    },
    tooltip: {
      trigger: "axis",
      formatter: function (params) {
        if (!params) return "";
        var item = Array.isArray(params) ? params[0] : params;
        if (!item || item.value == null) return "";
        return item.name + "<br>Score: " + displayScore(item.value);
      }
    },
    series: [
      {
        name: "Score",
        type: "bar",
        barWidth: "32%",
        data: data.map(function (row) { return row.score; }),
        itemStyle: { color: "#FF7018", borderRadius: [3, 3, 0, 0] },
        label: {
          show: true,
          position: "top",
          formatter: function (params) { return data[params.dataIndex].scoreDisplay; }
        }
      }
    ]
  };
}
