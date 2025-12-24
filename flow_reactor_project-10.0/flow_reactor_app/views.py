# flow_reactor_app/views.py
import os
import sys

# 添加这几行来确保Django环境正确初始化
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'flow_reactor_project.settings')

# 必须在导入Django模块之前配置环境
import django
django.setup()

# 然后再导入其他模块
import json
import math
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.integrate import solve_ivp
import logging
from django.conf import settings
from django.http import JsonResponse, HttpResponse, FileResponse
from django.views.decorators.csrf import csrf_exempt
from django.shortcuts import render
from .models import ReactorData  # 现在这个导入应该能正常工作了
import datetime
import uuid

# 后续代码保持不变...

# ==================== 配置日志和数据目录 ====================
logger = logging.getLogger(__name__)
DATA_DIR = os.path.join(settings.BASE_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# ==================== 配置常量 ====================
HISTORY_LIMIT = 30
DE_MAXITER = 50
DE_POPSIZE = 10
DE_MUTATION = (0.5, 1)
DE_RECOMBINATION = 0.7
DE_TOL = 0.05
DE_SEED = 42
MINIMIZE_MAXITER = 1000
MIN_CONCENTRATION = 1e-8
GAS_CONSTANT = 8.314  # J/(mol·K)

# 自动分配优化相关（快速筛选 + 最终精细拟合）
AUTO_MAX_CANDIDATES = 8
QUICK_DE_MAXITER = 15
QUICK_DE_POPSIZE = 6
AUTO_REFINE_TOPK = 3

# 字段名-中文-单位映射
FIELD_LABELS = {
    'diameter': ('直径', '米 (m)'),
    'length': ('长度', '米 (m)'),
    'heat_trans_coef': ('传热系数', '瓦/(平方米·开尔文) (W/(m²·K))'),
    'cooling_temp': ('冷却温度', '摄氏度 (°C)'),
    'density': ('密度', '千克/立方米 (kg/m³)'),
    'scp': ('比热容', '焦/(千克·开尔文) (J/(kg·K))'),
    'reaction_temp': ('反应温度', '摄氏度 (°C)'),
    'vol_rate': ('体积流量', '毫升/分钟 (mL/min)'),
    'x_data': ('长度数据', '厘米 (cm)'),
    'temp_data': ('温度数据', '摄氏度 (°C)'),
}

# ==================== 拟合参数范围 ====================
DEFAULT_PARAM_RANGES = [
    (100000000, 100000000000000),  # kinetic_a (1/s)
    (20000, 80000),  # kinetic_e (J/mol)
    (-500000, -20000)  # enthalpy_change (J/mol)
]


def generate_order_distributions(total_order, num_components=1, num_points=5):
    """生成组分反应级数分配组合（总级数固定）

    对于任意组件数，使用分维网格在 [0, total_order] 上生成候选分配，
    要求每个分配的各分量非负且和为 total_order。
    返回列表，每项为长度为 num_components 的分配列表。
    """
    total_order = float(total_order)
    num_points = max(2, int(num_points))

    if num_components == 2:
        n1_values = np.linspace(0, total_order, num_points)
        return [[round(float(n1), 2), round(float(total_order - n1), 2)] for n1 in n1_values]
    
    # 对于多组分，递归生成网格（限制组合数量为 num_points^(n-1)）
    grids = [np.linspace(0, total_order, num_points) for _ in range(num_components - 1)]

    distributions = []

    def rec_build(idx, partial):
        if idx == num_components - 1:
            s = sum(partial)
            last = total_order - s
            # 对于多组分情况
            if last >= -1e-8:
                dist = partial + [float(max(0.0, last))]
                distributions.append([round(float(x), 2) for x in dist])
            return
        for v in grids[idx]:
            # 剪枝：若当前部分和已超过 total_order，跳过
            if sum(partial) + v > total_order + 1e-8:
                continue
            rec_build(idx + 1, partial + [float(v)])

    rec_build(0, [])
    return distributions


# ========== 进度文件工具 ==========
def _progress_file_path(job_id):
    safe = str(job_id)
    return os.path.join(DATA_DIR, f"progress_{safe}.json")


def write_progress(job_id, payload: dict):
    try:
        path = _progress_file_path(job_id)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f)
    except Exception:
        logger.exception("写入进度文件失败")


def read_progress(job_id):
    try:
        path = _progress_file_path(job_id)
        if not os.path.exists(path):
            return None
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        logger.exception("读取进度文件失败")
        return None


# ==================== 反应器核心计算类 ====================
class FlowReactor:
    """流动反应器ODE求解器 - 采用CRP算法
    
    跟踪所有组分的浓度和温度分布，基于Arrhenius反应速率方程求解
    """

    def __init__(self, diameter, length, heat_trans_coef, cooling_temp, density, scp, 
                 reaction_temp, vol_rate, components, stoichiometry, reaction_orders, use_stoich_constraint=False):
        """初始化反应器参数
        
        Args:
            use_stoich_constraint: 若为True，使用计量比约束法（跟踪单组分）；否则所有组分独立求解
        """
        # 基础参数转换为float
        self.diameter = float(diameter)
        self.length = float(length)
        self.heat_trans_coef = float(heat_trans_coef)
        self.cooling_temp = float(cooling_temp)
        self.density = float(density)
        self.scp = float(scp)
        self.reaction_temp = float(reaction_temp)
        self.vol_rate = float(vol_rate)

        # 反应参数（转为numpy数组提升计算效率）
        self.components = components
        self.num_components = len(components)
        self.stoichiometry = np.array(stoichiometry, dtype=np.float64)
        self.reaction_orders = np.array(reaction_orders, dtype=np.float64)
        # 初始浓度数组（用于ODE初始条件）
        self.initial_concs = np.array([c.get('conc', 0.0) for c in components], dtype=np.float64)
        
        # 计算方法选择
        self.use_stoich_constraint = use_stoich_constraint
        # 若使用计量比约束，跟踪第一个组分（A组分）
        self.tracked_idx = 0

        # 拟合参数
        self.kinetic_a = None
        self.kinetic_e = None
        self.enthalpy_change = None

        # 几何衍生参数
        self.area = math.pi * (self.diameter / 2) ** 2
        self.volume = self.area * self.length
        
        # 预计算流速常数（避免重复计算）
        self._vol_rate_m3_s = self.vol_rate * 1e-6 / 60
        self._flow_velocity_const = 4 * self._vol_rate_m3_s / (math.pi * self.diameter ** 2)

    def solve_temp(self, x_output):
        """求解ODE：温度和浓度分布沿反应器长度的变化
        
        支持两种方法：
        1. 计量比约束法（use_stoich_constraint=True）：跟踪单组分，其他通过计量比推导
        2. 独立求解法（use_stoich_constraint=False）：所有组分独立求解
        """
        if self.use_stoich_constraint:
            return self._solve_with_stoich_constraint(x_output)
        else:
            return self._solve_independent(x_output)

    def _solve_with_stoich_constraint(self, x_output):
        """计量比约束法：跟踪单组分（A组分），其他通过计量比关系推导
        
        原理：ξ = (C_tracked - C0_j) / nu_j，然后 Ci = Ci0 + stoich_i * ξ
        """
        def reactor_ode(x, y):
            """微分方程组定义：state y = [C_tracked, T]"""
            C_tracked = y[0]
            T = y[1]

            # 流速 (m/s)
            v = self._flow_velocity_const

            # 验证拟合参数
            if not all([self.kinetic_a, self.kinetic_e]):
                raise ValueError("拟合参数未初始化")

            # 反应速率常数（Arrhenius）
            k = self.kinetic_a * np.exp(-self.kinetic_e / (GAS_CONSTANT * T))

            # 根据 tracked concentration 计算所有组分的实时浓度（基于反应进程 ξ）
            nu_j = self.stoichiometry[self.tracked_idx]
            C0_j = self.initial_concs[self.tracked_idx]
            
            if nu_j == 0:
                # 若被选为跟踪的计量比为0，直接使用初始数组的拷贝
                concs = self.initial_concs.copy()
            else:
                xi = (C_tracked - C0_j) / nu_j
                concs = self.initial_concs + self.stoichiometry * xi

            # 保证非负
            concs = np.maximum(concs, MIN_CONCENTRATION)

            # 反应速率 = k * ∏(Ci^ni)
            reaction_rate = k * np.prod(concs ** self.reaction_orders)
            reaction_rate = max(reaction_rate, 0)

            # 跟踪组分的浓度变化率 dCj/dx = -nu_j * r / v
            dCjdx = -nu_j * reaction_rate / v

            # 能量方程 dT/dx
            if self.enthalpy_change is None:
                raise ValueError("反应焓变未初始化")
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            heat_cooling = 4 * self.heat_trans_coef * (T - (self.cooling_temp + 273.15)) / self.diameter
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)

            return [dCjdx, dTdx]

        # 初始条件：仅跟踪选定组分和温度
        y0 = [self.initial_concs[self.tracked_idx], self.reaction_temp + 273.15]

        sol = solve_ivp(reactor_ode, [0, self.length], y0, method='LSODA', t_eval=x_output, dense_output=True)

        # 重建所有组分随 x 的浓度矩阵
        C_tracked_arr = sol.y[0]
        nu_j = self.stoichiometry[self.tracked_idx]
        C0_j = self.initial_concs[self.tracked_idx]
        if nu_j == 0:
            C_matrix = np.tile(self.initial_concs, (C_tracked_arr.size, 1))
        else:
            xi_arr = (C_tracked_arr - C0_j) / nu_j
            C_matrix = self.initial_concs[np.newaxis, :] + np.outer(xi_arr, self.stoichiometry)
            C_matrix = np.maximum(C_matrix, MIN_CONCENTRATION)

        T_output = sol.y[1]

        return sol.t, T_output, C_matrix

    def _solve_independent(self, x_output):
        """独立求解法：所有组分浓度独立演化
        
        ODE状态向量为 [C1, C2, ..., Cn, T]
        """
        def reactor_ode(x, y):
            """微分方程组定义：state y = [C1, C2, ..., Cn, T]"""
            concs = y[:-1]  # 所有组分浓度
            T = y[-1]       # 温度

            # 流速 (m/s)
            v = self._flow_velocity_const

            # 验证拟合参数
            if not all([self.kinetic_a, self.kinetic_e]):
                raise ValueError("拟合参数未初始化")

            # 反应速率常数（Arrhenius）
            k = self.kinetic_a * np.exp(-self.kinetic_e / (GAS_CONSTANT * T))

            # 保证浓度非负
            concs = np.maximum(concs, MIN_CONCENTRATION)

            # 反应速率 = k * ∏(Ci^ni)
            reaction_rate = k * np.prod(concs ** self.reaction_orders)
            reaction_rate = max(reaction_rate, 0)

            # 各组分浓度变化率：dCi/dx = nu_i * r / v
            dC_dx = self.stoichiometry * reaction_rate / v

            # 能量方程 dT/dx
            if self.enthalpy_change is None:
                raise ValueError("反应焓变未初始化")
            heat_reaction = -1000 * reaction_rate * self.enthalpy_change
            heat_cooling = 4 * self.heat_trans_coef * (T - (self.cooling_temp + 273.15)) / self.diameter
            dTdx = (heat_reaction - heat_cooling) / (self.density * self.scp * v)

            return list(dC_dx) + [dTdx]

        # 初始条件：所有组分初始浓度 + 反应温度
        y0 = list(self.initial_concs) + [self.reaction_temp + 273.15]

        sol = solve_ivp(reactor_ode, [0, self.length], y0, method='LSODA', t_eval=x_output, dense_output=True)

        # 提取结果
        C_matrix = sol.y[:-1].T  # 浓度矩阵：(n_points, n_components)
        T_output = sol.y[-1]      # 温度数组

        return sol.t, T_output, C_matrix

    def get_exit_concentration(self):
        """获取出口浓度"""
        if not all([self.kinetic_a, self.kinetic_e, self.enthalpy_change]):
            raise ValueError("拟合参数未初始化")
        _, _, C_exit = self.solve_temp(np.array([self.length]))
        return C_exit[0]


# ==================== 拟合目标函数 ====================
def objective(theta, x_data, temp_data, exit_conc_data, reactor):
    """优化目标函数：加权温度和浓度误差"""
    reactor.kinetic_a, reactor.kinetic_e, reactor.enthalpy_change = theta

    try:
        x_sim, T_sim, C_sim = reactor.solve_temp(x_data)
        if T_sim is None or C_sim is None:
            return np.inf

        epsilon = 1e-12

        # ========== 温度误差 ==========
        temp_data_K = np.array(temp_data) + 273.15
        T_sim_arr = np.array(T_sim)
        temp_relative_errors = np.abs((T_sim_arr - temp_data_K) / (temp_data_K + epsilon))
        temp_range = np.max(temp_data_K) - np.min(temp_data_K) + epsilon
        normalized_temp_error = np.mean(temp_relative_errors) / (temp_range / np.mean(temp_data_K) + epsilon)

        # ========== 浓度误差 ==========
        conc_error = 0.0
        if exit_conc_data is not None and len(exit_conc_data) > 0:
            exit_conc_sim = C_sim[-1]
            exit_conc_actual = np.array(exit_conc_data)
            reactant_indices = [i for i, s in enumerate(reactor.stoichiometry) if s < 0]
            conc_relative_errors = []
            for i in reactant_indices:
                if exit_conc_actual[i] > 0:
                    err = np.abs((exit_conc_sim[i] - exit_conc_actual[i]) / (exit_conc_actual[i] + epsilon))
                    conc_relative_errors.append(err)
            if conc_relative_errors:
                normalized_conc_error = np.mean(conc_relative_errors) / (np.mean(exit_conc_actual) + epsilon)
                conc_error = normalized_conc_error

        # ========== 总误差（加权组合） ==========
        total_error = 0.5 * normalized_temp_error +0.5 * conc_error
        return total_error

    except Exception as e:
        logger.warning(f"目标函数计算异常: {str(e)}")
        return np.inf


# ==================== 工具函数 ====================
def validate_input(data):
    """验证必填字段完整性和计量比    
    """
    required_fields = [
        'diameter', 'length', 'heat_trans_coef', 'cooling_temp', 'density', 'scp',
        'reaction_temp', 'vol_rate', 'components', 'stoichiometry', 'reaction_orders',
        'x_data', 'temp_data'
    ]
    return all(field in data for field in required_fields)


def save_fit_data(x_sim, T_sim, C_sim, input_data, filename=None):
    """保存拟合结果到文本文件"""
    if not filename:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"reactor_fit_{timestamp}.txt"
    file_path = os.path.join(DATA_DIR, filename)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            # 输入参数
            f.write("=== 反应器输入参数 ===\n")
            for key, (cn_name, unit) in FIELD_LABELS.items():
                if key in input_data:
                    f.write(f"{cn_name} ({unit}): {input_data[key]}\n")

            # 反应信息
            f.write("\n=== 反应组分信息 ===\n")
            f.write(f"组分: {[comp['name'] for comp in input_data['components']]}\n")
            f.write(f"化学计量比: {input_data['stoichiometry']}\n")
            f.write(f"反应级数: {input_data['reaction_orders']}\n")
            
            # 计算和显示总反应级数
            reactant_indices = [i for i, s in enumerate(input_data['stoichiometry']) if s < 0]
            total_reaction_order = sum(input_data['reaction_orders'][i] for i in reactant_indices)
            f.write(f"总反应级数: {total_reaction_order}\n")
            
            # 计量比统计
            f.write("\n=== 计量比统计 ===\n")
            reactant_indices = [i for i, s in enumerate(input_data['stoichiometry']) if s < 0]
            product_indices = [i for i, s in enumerate(input_data['stoichiometry']) if s > 0]
            reactants = [input_data['components'][i]['name'] for i in reactant_indices]
            reactant_stoich = [-input_data['stoichiometry'][i] for i in reactant_indices]
            products = [input_data['components'][i]['name'] for i in product_indices]
            product_stoich = [input_data['stoichiometry'][i] for i in product_indices]
            f.write(f"反应物: {list(zip(reactants, reactant_stoich))}\n")
            f.write(f"产物: {list(zip(products, product_stoich))}\n")
            
            # 拟合数据
            f.write("\n=== 拟合结果数据 ===\n")
            header = ["长度(cm)", "温度(°C)"] + [f"{comp['name']}(mol/L)" for comp in input_data['components']]
            f.write("\t".join(header) + "\n")
            for x, T, *Cs in zip(x_sim, T_sim, *C_sim.T):
                row = [f"{x * 100:.4f}", f"{T - 273.15:.4f}"] + [f"{c:.6f}" for c in Cs]
                f.write("\t".join(row) + "\n")
        
        logger.info(f"拟合数据已保存: {file_path}")
        return str(filename), str(file_path)
    except Exception as e:
        logger.error(f"保存拟合数据失败: {str(e)}")
        return None, None

# ==================== 视图函数 ====================
@csrf_exempt
def analyze_reactor(request):
    """
    核心接口：参数拟合(POST) / 历史查询(GET)
    
    POST: 接收反应器参数和实验数据，执行参数拟合
    - 前端发送的 reaction_orders 按用户输入的值使用（自动分配或手动输入）
    - 计量比(stoichiometry)根据反应物（负）和产物（正）定义，用于浓度计算
    
    GET: 返回历史拟合记录
    """
    if request.method == 'POST':
        try:
            input_data = json.loads(request.body)
        except json.JSONDecodeError:
            return JsonResponse({'success': False, 'error': "JSON格式错误"}, status=400)

        if not validate_input(input_data):
            return JsonResponse({'success': False, 'error': "缺少必填参数"}, status=400)

        # 初始化反应器
        try:
            auto_assign = input_data.get('auto_assign_orders', False)
            # job id 用于进度回显，若前端未提供则生成一个
            job_id = input_data.get('job_id') or str(uuid.uuid4())
            write_progress(job_id, {'percent': 1, 'phase': 'start', 'message': '准备拟合'})
            reactor = FlowReactor(
                diameter=input_data['diameter'],
                length=input_data['length'],
                heat_trans_coef=input_data['heat_trans_coef'],
                cooling_temp=input_data['cooling_temp'],
                density=input_data['density'],
                scp=input_data['scp'],
                reaction_temp=input_data['reaction_temp'],
                vol_rate=input_data['vol_rate'],
                components=input_data['components'],
                stoichiometry=input_data['stoichiometry'],
                reaction_orders=input_data['reaction_orders'],
                use_stoich_constraint=auto_assign
            )
            logger.info(f"analyze_reactor: auto_assign_orders={auto_assign}, use_stoich_constraint={reactor.use_stoich_constraint}")
            write_progress(job_id, {'percent': 2, 'phase': 'init', 'message': '反应器初始化完成'})
        except (ValueError, TypeError) as e:
            return JsonResponse({'success': False, 'error': f"参数格式错误: {str(e)}"}, status=400)

        # 处理实验数据
        try:
            x_data_raw = np.array(list(map(float, filter(None, input_data['x_data'].split())))) / 100
            temp_data = np.array(list(map(float, filter(None, input_data['temp_data'].split()))))
            
            if len(x_data_raw) != len(temp_data):
                return JsonResponse({'success': False, 'error': f"数据长度不匹配"}, status=400)

            exit_conc_data = None
            if 'conc_out' in input_data and input_data['conc_out']:
                exit_conc_data = list(map(float, filter(None, input_data['conc_out'].split())))
                if len(exit_conc_data) != reactor.num_components:
                    return JsonResponse({'success': False, 'error': "出口浓度数量不匹配"}, status=400)
        except ValueError as e:
            return JsonResponse({'success': False, 'error': f"数据格式错误: {str(e)}"}, status=400)

        # 参数拟合
        try:
            auto_assign = input_data.get('auto_assign_orders', False)
            # 如果启用自动分配且提供了总反应级数，则按8.0逻辑生成多种分配并逐一拟合
            if auto_assign and input_data.get('total_reaction_order') is not None:
                total_order = float(input_data.get('total_reaction_order'))
                distributions = generate_order_distributions(total_order, num_components=reactor.num_components, num_points=8)
                write_progress(job_id, {'percent': 5, 'phase': 'generate_distributions', 'message': f'生成候选分配: {len(distributions)} 个'})
                if not distributions:
                    return JsonResponse({'success': False, 'error': "无法生成反应级数分配，请检查总反应级数是否合理"}, status=400)

                best_score = np.inf
                best_result = None
                best_dist = None
                # 限制候选数量以控制计算量（等距采样）
                if len(distributions) > AUTO_MAX_CANDIDATES:
                    indices = np.linspace(0, len(distributions) - 1, AUTO_MAX_CANDIDATES, dtype=int)
                    sampled = [distributions[i] for i in indices]
                else:
                    sampled = distributions

                # 快速筛选阶段：使用较低代数的DE对候选进行快速评估，记录每个候选分数
                scored = []  # list of tuples (dist, score)
                for idx, dist in enumerate(sampled):
                    try:
                        reactor.reaction_orders = np.array(dist, dtype=np.float64)
                        de_result = differential_evolution(
                            func=objective,
                            bounds=DEFAULT_PARAM_RANGES,
                            args=(x_data_raw, temp_data, exit_conc_data, reactor),
                            strategy='best1bin',
                            maxiter=QUICK_DE_MAXITER,
                            popsize=QUICK_DE_POPSIZE,
                            mutation=DE_MUTATION,
                            recombination=DE_RECOMBINATION,
                            tol=DE_TOL,
                            seed=DE_SEED,
                            updating='immediate',
                            workers=1
                        )
                        local_result = minimize(
                            fun=objective,
                            x0=de_result.x,
                            args=(x_data_raw, temp_data, exit_conc_data, reactor),
                            method='powell',
                            options={'maxiter': int(MINIMIZE_MAXITER/10), 'ftol': 1e-4}
                        )
                        score = float(local_result.fun) if local_result is not None else np.inf
                        scored.append((dist, score))
                        # 更新快速筛选进度
                        try:
                            pct = 10 + int(40 * (idx + 1) / max(1, len(sampled)))
                            write_progress(job_id, {'percent': pct, 'phase': 'quick_scan', 'message': f'快速筛选 {idx+1}/{len(sampled)}'})
                        except Exception:
                            pass
                    except Exception as e:
                        logger.warning(f"快速筛选分配 {dist} 失败: {e}")
                        scored.append((dist, np.inf))
                        continue

                # 选择 top-k 最佳候选进入精细拟合
                scored_sorted = sorted(scored, key=lambda t: t[1])
                topk = min(len(scored_sorted), AUTO_REFINE_TOPK)
                if topk == 0 or scored_sorted[0][1] == np.inf:
                    return JsonResponse({'success': False, 'error': "快速筛选未找到可行分配"}, status=500)

                best_score = np.inf
                best_result = None
                best_dist = None

                # 对 top-k 候选逐一进行完整拟合，选择最优
                write_progress(job_id, {'percent': 55, 'phase': 'refine_start', 'message': f'开始对 top-{topk} 候选精细拟合'})
                for j, (dist, quick_score) in enumerate(scored_sorted[:topk]):
                    try:
                        reactor.reaction_orders = np.array(dist, dtype=np.float64)
                        de_result = differential_evolution(
                            func=objective,
                            bounds=DEFAULT_PARAM_RANGES,
                            args=(x_data_raw, temp_data, exit_conc_data, reactor),
                            strategy='best1bin',
                            maxiter=DE_MAXITER,
                            popsize=DE_POPSIZE,
                            mutation=DE_MUTATION,
                            recombination=DE_RECOMBINATION,
                            tol=DE_TOL,
                            seed=DE_SEED,
                            updating='immediate',
                            workers=1
                        )
                        local_result = minimize(
                            fun=objective,
                            x0=de_result.x,
                            args=(x_data_raw, temp_data, exit_conc_data, reactor),
                            method='powell',
                            options={'maxiter': MINIMIZE_MAXITER, 'ftol': 1e-6}
                        )
                        if local_result.fun < best_score:
                            best_score = local_result.fun
                            best_result = local_result
                            best_dist = dist
                        # 更新精细拟合进度
                        try:
                            pct = 60 + int(35 * (j + 1) / max(1, topk))
                            write_progress(job_id, {'percent': pct, 'phase': 'refine_scan', 'message': f'精细拟合 {j+1}/{topk}'})
                        except Exception:
                            pass
                    except Exception as e:
                        logger.error(f"对候选 {dist} 进行完整拟合失败: {e}")
                        continue

                if best_result is None or best_score == np.inf:
                    write_progress(job_id, {'percent': 100, 'phase': 'failed', 'message': '所有候选拟合失败'})
                    return JsonResponse({'success': False, 'error': "所有候选的完整拟合均失败"}, status=500)

                if best_result is None or best_score == np.inf:
                    return JsonResponse({'success': False, 'error': "所有反应级数分配的拟合均失败"}, status=500)

                # 使用最佳结果更新 reactor
                reactor.kinetic_a, reactor.kinetic_e, reactor.enthalpy_change = best_result.x
                reactor.reaction_orders = np.array(best_dist, dtype=np.float64)
                local_result = best_result

            else:
                # 普通流程：只拟合动力学参数（反应级数按前端输入或手动）
                write_progress(job_id, {'percent': 10, 'phase': 'single_fit_start', 'message': '开始单次拟合'})
                de_result = differential_evolution(
                    func=objective,
                    bounds=DEFAULT_PARAM_RANGES,
                    args=(x_data_raw, temp_data, exit_conc_data, reactor),
                    strategy='best1bin',
                    maxiter=DE_MAXITER,
                    popsize=DE_POPSIZE,
                    mutation=DE_MUTATION,
                    recombination=DE_RECOMBINATION,
                    tol=DE_TOL,
                    seed=DE_SEED,
                    updating='immediate',
                    workers=1
                )
                # 局部优化
                local_result = minimize(
                    fun=objective,
                    x0=de_result.x,
                    args=(x_data_raw, temp_data, exit_conc_data, reactor),
                    method='L-BFGS-B',
                    options={'maxiter': MINIMIZE_MAXITER, 'ftol': 1e-6}
                )
                if local_result.fun == np.inf:
                    write_progress(job_id, {'percent': 100, 'phase': 'failed', 'message': '拟合失败'})
                    return JsonResponse({'success': False, 'error': "拟合失败"}, status=500)
        except Exception as e:
            logger.error(f"拟合异常: {str(e)}")
            write_progress(job_id, {'percent': 100, 'phase': 'error', 'message': f'拟合异常: {str(e)}'})
            return JsonResponse({'success': False, 'error': f"拟合失败: {str(e)}"}, status=500)

        # 计算结果
        reactor.kinetic_a = local_result.x[0]
        reactor.kinetic_e = local_result.x[1]
        reactor.enthalpy_change = local_result.x[2]

        exit_conc = reactor.get_exit_concentration()
        conversion_rates = []
        for i in range(reactor.num_components):
            if reactor.stoichiometry[i] < 0:
                initial_conc = float(reactor.components[i]['conc'])
                conv = (initial_conc - exit_conc[i]) / initial_conc * 100
                conversion_rates.append((reactor.components[i]['name'], conv))

        # 生成模拟数据
        x_sim = np.linspace(0, reactor.length, 1000)
        x_sim, T_sim, C_sim = reactor.solve_temp(x_sim)

        # 完成，写入 100%
        try:
            write_progress(job_id, {'percent': 100, 'phase': 'done', 'message': '拟合完成'})
        except Exception:
            pass

        # 计量比统计
        reactant_indices = [i for i, s in enumerate(reactor.stoichiometry) if s < 0]
        product_indices = [i for i, s in enumerate(reactor.stoichiometry) if s > 0]
        reactant_stoich = [reactor.stoichiometry[i] for i in reactant_indices]
        product_stoich = [reactor.stoichiometry[i] for i in product_indices]
        
        # 计算总反应级数（所有反应物的反应级数之和）
        total_reaction_order = sum(reactor.reaction_orders[i] for i in reactant_indices)
        
        # 保存文件
        saved_filename, saved_path = save_fit_data(x_sim, T_sim, C_sim, input_data)

        # 组装结果
        result_data = {
            'pre_exponential_factor': f"{reactor.kinetic_a:.2e} 1/s",
            'activation_energy': f"{reactor.kinetic_e:.0f} J/mol",
            'enthalpy_change': f"{reactor.enthalpy_change:.0f} J/mol",
            'calculation_mode': 'Stoich' if reactor.use_stoich_constraint else 'CRP',
            'components': reactor.components,
            'stoichiometry': reactor.stoichiometry.tolist(),
            'stoichiometry_info': {
                'reactants': [reactor.components[i]['name'] for i in reactant_indices],
                'reactant_stoich': [-s for s in reactant_stoich],  # 转为正数显示
                'products': [reactor.components[i]['name'] for i in product_indices],
                'product_stoich': list(product_stoich),
            },
            'reaction_orders': reactor.reaction_orders.tolist(),
            'total_reaction_order': total_reaction_order,
            'exit_concentration': [f"{c:.6f} mol/L" for c in exit_conc],
            'conversion_rate': [f"{name}: {conv:.2f}%" for name, conv in conversion_rates],
            'saved_filename': saved_filename,
            'saved_path': saved_path,
            'input_data': input_data,
            'x_sim': x_sim.tolist(),
            'T_sim': T_sim.tolist(),
            'C_sim': C_sim.tolist(),
        }

        # 保存到数据库
        ReactorData.objects.create(input_data=input_data, result_data=result_data)

        return JsonResponse({'success': True, 'result': result_data}, status=200)

    elif request.method == 'GET':
        try:
            history = ReactorData.objects.all().order_by('-timestamp')[:HISTORY_LIMIT]
            history_list = [{
                'id': str(record.id),
                'timestamp': record.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                'input_data': record.input_data,
                'result_data': record.result_data,
                'brief': f"转化率: {record.result_data.get('conversion_rate', ['N/A'])[0]} | {record.timestamp.strftime('%m-%d %H:%M')}"
            } for record in history]
            return JsonResponse({'success': True, 'history': history_list, 'count': len(history_list)}, status=200)
        except Exception as e:
            logger.error(f"查询历史失败: {str(e)}")
            return JsonResponse({'success': False, 'error': "获取历史记录失败"}, status=500)
    
    return JsonResponse({'success': False, 'error': "不支持的HTTP方法"}, status=405)


@csrf_exempt
def delete_history(request, record_id):
    """删除单条历史记录"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': "仅支持POST"}, status=405)
    
    try:
        ReactorData.objects.filter(id=record_id).delete()
        return JsonResponse({'success': True, 'message': "已删除"}, status=200)
    except Exception as e:
        logger.error(f"删除失败: {str(e)}")
        return JsonResponse({'success': False, 'error': "删除失败"}, status=500)


@csrf_exempt
def clear_history(request):
    """清空所有历史记录"""
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': "仅支持POST"}, status=405)
    
    try:
        ReactorData.objects.all().delete()
        return JsonResponse({'success': True, 'message': "已清空"}, status=200)
    except Exception as e:
        logger.error(f"清空失败: {str(e)}")
        return JsonResponse({'success': False, 'error': "清空失败"}, status=500)


def download_data(request, filename):
    """下载拟合结果数据文件"""
    file_path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(file_path):
        return HttpResponse("文件不存在", status=404)

    try:
        return FileResponse(open(file_path, 'rb'), as_attachment=True, filename=filename)
    except Exception as e:
        logger.error(f"下载失败: {str(e)}")
        return HttpResponse("下载失败", status=500)


@csrf_exempt
def progress_status(request, job_id):
    """查询后台计算进度（GET）"""
    if request.method != 'GET':
        return JsonResponse({'success': False, 'error': '仅支持GET'}, status=405)
    prog = read_progress(job_id)
    if not prog:
        return JsonResponse({'success': False, 'error': '无进度信息', 'percent': 0}, status=200)
    return JsonResponse({'success': True, 'progress': prog, 'percent': prog.get('percent', 0), 'message': prog.get('message', '')}, status=200)


def index(request):
    """渲染主页模板"""
    # 默认配置数据
    default_data = {
        'diameter': '0.01',
        'length': '1.0',
        'heat_trans_coef': '50',
        'cooling_temp': '25',
        'density': '1000',
        'scp': '4186',
        'reaction_temp': '30',
        'vol_rate': '10',
        'x_data': '0 20 40 60 80 100',
        'temp_data': '30 38 45 49 51 52',
    }
    
    return render(request, 'index.html', {'default_data': default_data})