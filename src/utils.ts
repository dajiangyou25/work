/**
 * 工具函数
 */

export const indexToLabel = (index: number): string => {
  let label = "";
  let i = index + 1;
  while (i > 0) {
    const rem = (i - 1) % 26;
    label = String.fromCharCode(65 + rem) + label;
    i = Math.floor((i - 1) / 26);
  }
  return label;
};

export const formatNumber = (num: number, decimals: number = 2): string => {
  return parseFloat(num.toFixed(decimals)).toString();
};

export const parseSpaceDelimitedData = (input: string): number[] => {
  return input
    .split(/\s+/)
    .filter(Boolean)
    .map(Number)
    .filter((n) => !isNaN(n));
};

export const validateFormData = (
  data: Record<string, any>
): { valid: boolean; message?: string } => {
  const { diameter, length, vol_rate, x_data, temp_data, components } = data;

  if (!diameter || !length || !vol_rate) {
    return { valid: false, message: "反应器参数不能为空" };
  }
  if (diameter <= 0 || length <= 0 || vol_rate <= 0) {
    return { valid: false, message: "反应器参数必须大于 0" };
  }

  const xPoints = parseSpaceDelimitedData(x_data);
  const tempPoints = parseSpaceDelimitedData(temp_data);

  if (xPoints.length === 0 || tempPoints.length === 0) {
    return { valid: false, message: "长度和温度数据不能为空" };
  }
  if (xPoints.length !== tempPoints.length) {
    return {
      valid: false,
      message: `数据长度不匹配（长度 ${xPoints.length} 个，温度 ${tempPoints.length} 个）`,
    };
  }

  if (!components || components.length === 0) {
    return { valid: false, message: "至少需要 1 个反应组分" };
  }

  return { valid: true };
};
