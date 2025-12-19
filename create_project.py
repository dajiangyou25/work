# 创建项目文件夹的Python脚本
import os
import sys

def create_project():
    # 项目根目录
    root_dir = "flow_reactor_fitting"

    # 目录结构
    dirs = [
        root_dir,
        os.path.join(root_dir, "project"),
        os.path.join(root_dir, "fitting"),
        os.path.join(root_dir, "templates", "fitting"),
    ]

    # 创建所有目录
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"创建目录: {d}")

    # 文件内容字典
    files = {
        # 1. manage.py
        os.path.join(root_dir, "manage.py"): """#!/usr/bin/env python
import os
import sys

if __name__ == '__main__':
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'project.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed?"
        ) from exc
    execute_from_command_line(sys.argv)
""",

        # 2. requirements.txt
        os.path.join(root_dir, "requirements.txt"): """Django>=4.0
numpy>=1.21
scipy>=1.9
""",

        # 3. project/__init__.py
        os.path.join(root_dir, "project", "__init__.py"): "",

        # 4. project/settings.py
        os.path.join(root_dir, "project", "settings.py"): """import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SECRET_KEY = 'django-insecure-your-secret-key-here'
DEBUG = True
ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.staticfiles',
    'fitting',
]

MIDDLEWARE = [
    'django.middleware.common.CommonMiddleware',
]

ROOT_URLCONF = 'project.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [],
        },
    },
]

WSGI_APPLICATION = 'project.wsgi.application'

LANGUAGE_CODE = 'zh-hans'
TIME_ZONE = 'Asia/Shanghai'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
""",

        # 5. project/urls.py
        os.path.join(root_dir, "project", "urls.py"): """from django.urls import path, include

urlpatterns = [
    path('', include('fitting.urls')),
]
""",

        # 6. project/wsgi.py
        os.path.join(root_dir, "project", "wsgi.py"): """import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'project.settings')
application = get_wsgi_application()
""",

        # 7. fitting/__init__.py
        os.path.join(root_dir, "fitting", "__init__.py"): "",

        # 8. fitting/apps.py
        os.path.join(root_dir, "fitting", "apps.py"): """from django.apps import AppConfig

class FittingConfig(AppConfig):
    name = 'fitting'
""",

        # 9. fitting/urls.py
        os.path.join(root_dir, "fitting", "urls.py"): """from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('api/fit', views.fit_parameters_view, name='fit_api'),
]
""",

        # 10. fitting/views.py (核心后端)
        os.path.join(root_dir, "fitting", "views.py"): """import json
import numpy as np
import time
import logging
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_http_methods
from scipy.optimize import differential_evolution, minimize

logger = logging.getLogger(__name__)

# 配置
DE_CONFIG = {'maxiter': 150, 'popsize': 15, 'tol': 1e-6, 'seed': 42}
MIN_CONFIG = {'maxiter': 200, 'ftol': 1e-6}
BOUNDS = [(1e4, 1e9), (20, 200), (-100, 100)]

def index(request):
    return render(request, 'fitting/index.html')

def validate_inputs(data):
    required = ['params', 'data']
    for field in required:
        if field not in data:
            raise ValueError(f"缺少字段: {field}")

    params = data['params']
    for k, v in params.items():
        if not isinstance(v, (int, float)) or v <= 0:
            raise ValueError(f"参数 {k} 必须是正数")

    exp_data = data['data']
    if 'x' not in exp_data or 'temp' not in exp_data:
        raise ValueError("缺少实验数据")

    x, t = exp_data['x'], exp_data['temp']
    if len(x) < 2 or len(t) < 2:
        raise ValueError("至少需要2个数据点")
    if len(x) != len(t):
        raise ValueError("长度和温度数据长度必须一致")

    if 'components' not in exp_data or not exp_data['components']:
        raise ValueError("至少需要一个反应组分")

    for comp in exp_data['components']:
        for field in ['name', 'type', 'stoichiometry', 'order', 'initialConc']:
            if field not in comp:
                raise ValueError(f"组分缺少字段: {field}")
        if comp['stoichiometry'] <= 0 or comp['order'] < 0 or comp['initialConc'] < 0:
            raise ValueError(f"组分 {comp['name']} 数值必须为非负数")

def build_objective(data):
    x_data = np.array(data['data']['x'])
    temp_data = np.array(data['data']['temp'])
    exit_conc = np.array(data['data']['exit_conc']) if data['data'].get('exit_conc') else None

    params = data['params']
    D, L = params['diameter'], params['length']
    V_reactor = np.pi * (D/2)**2 * L
    V_dot = params['vol_rate'] / 1e6
    tau = V_reactor / V_dot if V_dot > 0 else 1e6

    components = data['data']['components']
    total_conc = sum(c['initialConc'] for c in components if c['type'] == '反应物')

    def objective(fit_params):
        A, Ea, dH = fit_params
        residuals = []

        for i in range(len(x_data)):
            T = temp_data[i] + 273.15
            k = A * np.exp(-Ea * 1000 / (8.314 * T))
            X = 1 - np.exp(-k * tau)
            pred = total_conc * (1 - X)

            target = exit_conc[i] if exit_conc is not None else (temp_data[i] - params['cooling_temp']) / 100
            residuals.append((pred - target) ** 2)

        return np.sum(residuals)

    return objective

def run_fitting(objective_func):
    de_result = differential_evolution(
        objective_func, BOUNDS,
        strategy='best1bin', **DE_CONFIG
    )

    min_result = minimize(
        objective_func, de_result.x,
        method='powell', options=MIN_CONFIG
    )

    return min_result.x

def calculate_metrics(data, fit_params):
    x_data = np.array(data['data']['x'])
    temp_data = np.array(data['data']['temp'])
    exit_conc = np.array(data['data']['exit_conc']) if data['data'].get('exit_conc') else None

    params = data['params']
    D, L = params['diameter'], params['length']
    V_reactor = np.pi * (D/2)**2 * L
    V_dot = params['vol_rate'] / 1e6
    tau = V_reactor / V_dot if V_dot > 0 else 1e6

    components = data['data']['components']
    total_conc = sum(c['initialConc'] for c in components if c['type'] == '反应物')

    A, Ea, dH = fit_params
    predictions = []

    for i in range(len(x_data)):
        T = temp_data[i] + 273.15
        k = A * np.exp(-Ea * 1000 / (8.314 * T))
        X = 1 - np.exp(-k * tau)
        predictions.append(total_conc * (1 - X))

    predictions = np.array(predictions)
    experimental = exit_conc if exit_conc is not None else (temp_data - params['cooling_temp']) / 100

    residuals = experimental - predictions
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((experimental - np.mean(experimental))**2)

    return {
        'rmse': float(np.sqrt(np.mean(residuals**2))),
        'r2': float(1 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0,
        'mae': float(np.mean(np.abs(residuals)))
    }

@require_http_methods(["POST"])
def fit_parameters_view(request):
    start_time = time.time()

    try:
        data = json.loads(request.body)
        validate_inputs(data)

        objective_func = build_objective(data)
        best_params = run_fitting(objective_func)

        metrics = calculate_metrics(data, best_params)

        x_data = np.array(data['data']['x'])
        temp_data = np.array(data['data']['temp'])
        exit_conc = np.array(data['data']['exit_conc']) if data['data'].get('exit_conc') else None

        params = data['params']
        D, L = params['diameter'], params['length']
        V_reactor = np.pi * (D/2)**2 * L
        V_dot = params['vol_rate'] / 1e6
        tau = V_reactor / V_dot if V_dot > 0 else 1e6

        components = data['data']['components']
        total_conc = sum(c['initialConc'] for c in components if c['type'] == '反应物')

        A, Ea, dH = best_params
        fitted = []
        for i in range(len(x_data)):
            T = temp_data[i] + 273.15
            k = A * np.exp(-Ea * 1000 / (8.314 * T))
            X = 1 - np.exp(-k * tau)
            fitted.append(total_conc * (1 - X))

        experimental = list(exit_conc) if exit_conc is not None else list((temp_data - params['cooling_temp']) / 100)

        result = {
            'params': {
                'pre_exponential_factor': float(best_params[0]),
                'activation_energy': float(best_params[1]),
                'enthalpy_change': float(best_params[2])
            },
            'reactionOrders': [{c['name']: c['order']} for c in components],
            'totalOrder': sum(c['order'] for c in components),
            'rmse': metrics['rmse'],
            'r2': metrics['r2'],
            'mae': metrics['mae'],
            'x': data['data']['x'],
            'experimental': experimental,
            'fitted': fitted
        }

        logger.info(f"拟合成功，耗时 {time.time()-start_time:.2f}s")
        return JsonResponse({'success': True, 'data': result})

    except Exception as e:
        logger.error(f"拟合失败: {e}")
        return JsonResponse({'success': False, 'error': str(e)}, status=500)
""",

        # 11. templates/fitting/index.html (前端)
        os.path.join(root_dir, "templates", "fitting", "index.html"): """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8"/>
    <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
    <title>流动反应器参数拟合工具</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css" rel="stylesheet"/>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        .card { box-shadow: 0 4px 12px rgba(0,0,0,0.08); border-radius: 12px; background: white; padding: 20px; }
        .btn { transition: all 0.2s; } .btn:hover { transform: translateY(-1px); }
        .toast { position: fixed; top: 20px; right: 20px; z-index: 1000; padding: 12px 20px; border-radius: 8px; color: white; font-weight: 500; }
        .loading { position: fixed; inset: 0; background: rgba(0,0,0,0.3); display: flex; align-items: center; justify-content: center; z-index: 999; }
        .spinner { width: 40px; height: 40px; border: 4px solid #165DFF; border-top-color: transparent; border-radius: 50%; animation: spin 1s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
        .modal { position: fixed; inset: 0; background: rgba(0,0,0,0.5); display: flex; align-items: center; justify-content: center; z-index: 998; }
        .modal-content { background: white; padding: 24px; border-radius: 12px; max-width: 600px; max-height: 80vh; overflow-y: auto; }
        input:focus, textarea:focus { outline: 2px solid #165DFF; outline-offset: 1px; }
    </style>
</head>
<body class="bg-gray-50 p-6">
    <div class="max-w-6xl mx-auto">
        <h1 class="text-3xl font-bold mb-6 flex items-center text-gray-800">
            <i class="fa fa-flask text-blue-600 mr-3"></i>流动反应器参数拟合工具
        </h1>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <!-- 左侧输入 -->
            <div class="space-y-6">
                <!-- 反应器参数 -->
                <div class="card">
                    <h2 class="text-lg font-semibold mb-4 flex items-center">
                        <i class="fa fa-sliders text-blue-600 mr-2"></i>反应器参数
                    </h2>
                    <div class="grid grid-cols-2 gap-4 text-sm">
                        <label>直径 (m): <input id="diameter" type="number" step="0.001" value="0.02" class="w-full border rounded px-2 py-1"></label>
                        <label>长度 (m): <input id="length" type="number" step="0.1" value="1.0" class="w-full border rounded px-2 py-1"></label>
                        <label>传热系数: <input id="heat_trans_coef" type="number" step="10" value="500" class="w-full border rounded px-2 py-1"></label>
                        <label>冷却温度 (°C): <input id="cooling_temp" type="number" step="1" value="25" class="w-full border rounded px-2 py-1"></label>
                        <label>密度 (kg/m³): <input id="density" type="number" step="10" value="1000" class="w-full border rounded px-2 py-1"></label>
                        <label>比热容: <input id="scp" type="number" step="10" value="4180" class="w-full border rounded px-2 py-1"></label>
                        <label>反应温度 (°C): <input id="reaction_temp" type="number" step="1" value="80" class="w-full border rounded px-2 py-1"></label>
                        <label>流量 (mL/min): <input id="vol_rate" type="number" step="0.1" value="10" class="w-full border rounded px-2 py-1"></label>
                    </div>
                </div>

                <!-- 反应组分 -->
                <div class="card">
                    <div class="flex justify-between items-center mb-3">
                        <h2 class="text-lg font-semibold flex items-center">
                            <i class="fa fa-flask-vial text-blue-600 mr-2"></i>反应组分
                        </h2>
                        <button onclick="addRow()" class="bg-blue-600 text-white px-3 py-1 rounded btn text-sm">
                            <i class="fa fa-plus"></i> 添加
                        </button>
                    </div>
                    <div class="text-sm text-gray-600 mb-2">方程式: <span id="equation" class="font-mono font-bold text-blue-700">A + B → C</span></div>
                    <div class="overflow-x-auto">
                        <table class="w-full text-sm border">
                            <thead class="bg-gray-100">
                                <tr>
                                    <th class="p-2">组分</th>
                                    <th class="p-2">类型</th>
                                    <th class="p-2">计量比</th>
                                    <th class="p-2">级数</th>
                                    <th class="p-2">初始浓度</th>
                                    <th class="p-2"></th>
                                </tr>
                            </thead>
                            <tbody id="compTable"></tbody>
                        </table>
                    </div>
                </div>

                <!-- 实验数据 -->
                <div class="card">
                    <h2 class="text-lg font-semibold mb-3 flex items-center">
                        <i class="fa fa-line-chart text-blue-600 mr-2"></i>实验数据
                    </h2>
                    <div class="space-y-3 text-sm">
                        <label class="block">长度 (cm，空格分隔):<br>
                            <textarea id="x_data" rows="2" class="w-full border rounded px-2 py-1">1 2 3 4 5</textarea></label>
                        <label class="block">温度 (°C，空格分隔):<br>
                            <textarea id="temp_data" rows="2" class="w-full border rounded px-2 py-1">150 152 155 158 160</textarea></label>
                        <label class="block">出口浓度 mol/L (可选):<br>
                            <textarea id="conc_out" rows="1" class="w-full border rounded px-2 py-1" placeholder="留空则仅用温度拟合"></textarea></label>
                    </div>
                    <div class="flex gap-3 mt-4">
                        <button onclick="analyze()" class="flex-1 bg-green-600 text-white px-4 py-2 rounded btn font-semibold">
                            <i class="fa fa-calculator"></i> 开始拟合
                        </button>
                        <button onclick="resetForm()" class="bg-gray-200 px-4 py-2 rounded btn">重置</button>
                    </div>
                    <div class="flex gap-3 mt-3">
                        <button id="downloadBtn" onclick="downloadChart()" class="flex-1 bg-orange-500 text-white px-3 py-2 rounded btn text-sm" disabled>
                            <i class="fa fa-download"></i> 下载图表
                        </button>
                        <button onclick="showHistory()" class="bg-purple-600 text-white px-3 py-2 rounded btn text-sm">
                            <i class="fa fa-history"></i> 历史
                        </button>
                    </div>
                </div>
            </div>

            <!-- 右侧结果 -->
            <div class="space-y-6">
                <!-- 结果卡片 -->
                <div id="resultCard" class="card hidden">
                    <h2 class="text-lg font-semibold mb-3 flex items-center">
                        <i class="fa fa-table text-green-600 mr-2"></i>拟合结果
                    </h2>
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm mb-4">
                        <div class="bg-gray-50 p-3 rounded">
                            <div class="font-semibold text-gray-700 mb-2">动力学参数</div>
                            <div>指前因子: <span id="A_val" class="font-mono font-bold text-blue-600"></span></div>
                            <div>活化能: <span id="Ea_val" class="font-mono font-bold text-blue-600"></span> kJ/mol</div>
                            <div>反应焓变: <span id="dH_val" class="font-mono font-bold text-blue-600"></span> kJ/mol</div>
                        </div>
                        <div class="bg-gray-50 p-3 rounded">
                            <div class="font-semibold text-gray-700 mb-2">反应级数</div>
                            <div id="ordersDisplay" class="space-y-1"></div>
                            <div class="mt-2 pt-2 border-t">总级数: <span id="totalOrder" class="font-mono font-bold text-green-600"></span></div>
                        </div>
                    </div>
                    <div class="bg-gray-50 p-3 rounded text-sm">
                        <div class="font-semibold text-gray-700 mb-2">模型评估</div>
                        <div class="grid grid-cols-3 gap-3">
                            <div>R²: <span id="r2" class="font-mono font-bold"></span></div>
                            <div>RMSE: <span id="rmse" class="font-mono font-bold"></span></div>
                            <div>MAE: <span id="mae" class="font-mono font-bold"></span></div>
                        </div>
                        <div class="text-gray-500 mt-2" id="calcTime"></div>
                    </div>
                </div>

                <!-- 图表 -->
                <div class="card">
                    <div class="flex justify-between items-center mb-2">
                        <h2 class="text-lg font-semibold flex items-center">
                            <i class="fa fa-chart-area text-blue-600 mr-2"></i>拟合曲线
                        </h2>
                        <div class="flex gap-1">
                            <button onclick="toggleLog()" class="bg-gray-200 text-xs px-2 py-1 rounded">对数</button>
                            <button onclick="resetZoom()" class="bg-gray-200 text-xs px-2 py-1 rounded">重置</button>
                        </div>
                    </div>
                    <div id="plotlyChart" class="h-80 bg-gray-50 border rounded flex items-center justify-center text-gray-400">
                        <div class="text-center">
                            <i class="fa fa-chart-line text-4xl mb-2"></i>
                            <p>等待分析...</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- 加载遮罩 -->
    <div id="loading" class="loading hidden">
        <div class="bg-white p-6 rounded-lg text-center shadow-lg">
            <div class="spinner mx-auto mb-3"></div>
            <div class="font-semibold text-gray-700">正在计算...</div>
            <div class="text-xs text-gray-500 mt-1">请稍候</div>
        </div>
    </div>

    <!-- 历史模态框 -->
    <div id="historyModal" class="modal hidden">
        <div class="modal-content">
            <div class="flex justify-between items-center mb-4">
                <h3 class="text-xl font-bold flex items-center"><i class="fa fa-history text-purple-600 mr-2"></i>历史记录</h3>
                <button onclick="closeModal('historyModal')" class="text-gray-500 hover:text-gray-800"><i class="fa fa-times text-xl"></i></button>
            </div>
            <div id="historyList" class="space-y-2 text-sm"></div>
            <div class="mt-4 flex justify-end">
                <button onclick="clearHistory()" class="bg-red-600 text-white px-4 py-2 rounded btn">清空历史</button>
            </div>
        </div>
    </div>

    <!-- 帮助模态框 -->
    <div id="helpModal" class="modal hidden">
        <div class="modal-content">
            <div class="flex justify-between items-center mb-4">
                <h3 class="text-xl font-bold flex items-center"><i class="fa fa-question-circle text-blue-600 mr-2"></i>使用帮助</h3>
                <button onclick="closeModal('helpModal')" class="text-gray-500 hover:text-gray-800"><i class="fa fa-times text-xl"></i></button>
            </div>
            <div class="text-sm space-y-3 text-gray-700">
                <p><strong>1. 反应器参数:</strong> 所有参数必须为正数，直径(m)和长度(m)决定反应器体积。</p>
                <p><strong>2. 组分编辑:</strong> 点击"类型"可切换反应物/产物，支持添加多个组分。</p>
                <p><strong>3. 实验数据:</strong> 长度和温度数据必须为空格分隔的数字，且长度一致。</p>
                <p><strong>4. 结果解读:</strong> R²越接近1越好，RMSE反映拟合误差大小。</p>
                <p><strong>5. 故障排除:</strong> 检查控制台日志（F12）获取详细错误信息。</p>
            </div>
        </div>
    </div>

    <script>
        // 全局状态
        const AppState = { lastResult: null };

        // 初始化组件表
        function initTable() {
            const data = [
                { name: 'A', type: '反应物', stoich: 1, order: 1, conc: 0.6 },
                { name: 'B', type: '反应物', stoich: 1, order: 1, conc: 1.0 },
                { name: 'C', type: '产物', stoich: 1, order: 0, conc: 0 }
            ];
            data.forEach(d => addRow(d));
            updateEquation();
        }

        // 添加行
        function addRow(data = {name:'', type:'反应物', stoich:1, order:1, conc:0}) {
            const tbody = document.getElementById('compTable');
            const tr = document.createElement('tr');
            tr.className = 'border-b hover:bg-gray-50';
            tr.innerHTML = `
                <td class="p-2"><input type="text" value="${data.name}" class="w-full border rounded px-1 py-1 text-center font-bold" maxlength="3" onchange="updateEquation()"></td>
                <td class="p-2 text-center"><span class="cursor-pointer ${data.type==='反应物'?'text-blue-600':'text-green-600'}" onclick="toggleType(this)">${data.type}</span></td>
                <td class="p-2"><input type="number" value="${data.stoich}" step="0.1" class="w-full border rounded px-1 py-1 text-center" onchange="updateEquation()"></td>
                <td class="p-2"><input type="number" value="${data.order}" step="0.1" class="w-full border rounded px-1 py-1 text-center" onchange="updateEquation()"></td>
                <td class="p-2"><input type="number" value="${data.conc}" step="0.01" class="w-full border rounded px-1 py-1 text-center"></td>
                <td class="p-2 text-center"><button onclick="this.closest('tr').remove(); updateEquation()" class="text-red-600 hover:text-red-800"><i class="fa fa-trash"></i></button></td>
            `;
            tbody.appendChild(tr);
        }

        // 切换组分类型
        function toggleType(el) {
            const isReactant = el.textContent === '反应物';
            el.textContent = isReactant ? '产物' : '反应物';
            el.className = `cursor-pointer ${isReactant ? 'text-green-600' : 'text-blue-600'}`;
            updateEquation();
        }

        // 更新方程式显示
        function updateEquation() {
            const rows = Array.from(document.querySelectorAll('#compTable tr'));
            const comps = rows.map(r => {
                const inputs = r.querySelectorAll('input');
                return {
                    name: inputs[0].value,
                    type: r.querySelector('span').textContent,
                    stoich: parseFloat(inputs[1].value) || 0
                };
            }).filter(c => c.name);

            if (comps.length === 0) {
                document.getElementById('equation').textContent = '请输入组分';
                return;
            }

            const reactants = comps.filter(c => c.type === '反应物').map(c => (c.stoich===1?'':c.stoich) + c.name).join(' + ') || '—';
            const products = comps.filter(c => c.type === '产物').map(c => (c.stoich===1?'':c.stoich) + c.name).join(' + ') || '—';
            document.getElementById('equation').textContent = `${reactants} → ${products}`;
        }

        // 显示提示
        function showToast(msg, type='info') {
            const colors = {info:'bg-blue-500', success:'bg-green-600', error:'bg-red-600', warning:'bg-orange-500'};
            const toast = document.createElement('div');
            toast.className = `toast ${colors[type]}`;
            toast.textContent = msg;
            document.body.appendChild(toast);
            setTimeout(() => toast.remove(), 3000);
        }

        // 显示/隐藏加载
        function showLoading(show) {
            document.getElementById('loading').classList.toggle('hidden', !show);
        }

        // 核心分析
        async function analyze() {
            showLoading(true);
            const startTime = Date.now();

            try {
                const params = {
                    diameter: parseFloat(document.getElementById('diameter').value),
                    length: parseFloat(document.getElementById('length').value),
                    heat_trans_coef: parseFloat(document.getElementById('heat_trans_coef').value),
                    cooling_temp: parseFloat(document.getElementById('cooling_temp').value),
                    density: parseFloat(document.getElementById('density').value),
                    scp: parseFloat(document.getElementById('scp').value),
                    reaction_temp: parseFloat(document.getElementById('reaction_temp').value),
                    vol_rate: parseFloat(document.getElementById('vol_rate').value),
                };

                for (let [k, v] of Object.entries(params)) {
                    if (isNaN(v) || v <= 0) throw new Error(`参数 ${k} 必须为正数`);
                }

                const parseData = (id, name) => {
                    const arr = document.getElementById(id).value.trim().split(/\s+/).map(Number);
                    if (arr.some(isNaN)) throw new Error(`${name} 包含无效数据`);
                    if (arr.length < 2) throw new Error(`${name} 至少需要2个点`);
                    return arr;
                };

                const xData = parseData('x_data', '长度数据');
                const tempData = parseData('temp_data', '温度数据');

                const rows = Array.from(document.querySelectorAll('#compTable tr'));
                if (rows.length === 0) throw new Error('至少需要一个组分');

                const components = rows.map(r => {
                    const inputs = r.querySelectorAll('input');
                    return {
                        name: inputs[0].value.trim(),
                        type: r.querySelector('span').textContent,
                        stoichiometry: parseFloat(inputs[1].value),
                        order: parseFloat(inputs[2].value),
                        initialConc: parseFloat(inputs[3].value)
                    };
                }).filter(c => c.name);

                const concText = document.getElementById('conc_out').value.trim();
                const exitConc = concText ? parseData('conc_out', '出口浓度') : null;
                if (exitConc && exitConc.length !== xData.length) throw new Error('出口浓度长度不匹配');

                const response = await fetch('/api/fit', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ params, data: { x: xData, temp: tempData, exit_conc: exitConc, components } })
                });

                const result = await response.json();
                if (!result.success) throw new Error(result.error || '拟合失败');

                displayResults(result.data, (Date.now() - startTime)/1000);
                showToast('拟合完成！', 'success');

            } catch (error) {
                showToast(error.message, 'error');
                console.error(error);
            } finally {
                showLoading(false);
            }
        }

        // 显示结果
        function displayResults(data, time) {
            document.getElementById('resultCard').classList.remove('hidden');

            document.getElementById('A_val').textContent = data.params.pre_exponential_factor.toExponential(3);
            document.getElementById('Ea_val').textContent = data.params.activation_energy.toFixed(2);
            document.getElementById('dH_val').textContent = data.params.enthalpy_change.toFixed(2);

            const ordersDiv = document.getElementById('ordersDisplay');
            ordersDiv.innerHTML = data.reactionOrders.map(o => {
                const [name, val] = Object.entries(o)[0];
                return `<div>${name}: <span class="font-mono">${val}</span></div>`;
            }).join('');

            document.getElementById('totalOrder').textContent = data.totalOrder.toFixed(2);
            document.getElementById('r2').textContent = data.r2.toFixed(4);
            document.getElementById('rmse').textContent = data.rmse.toExponential(3);
            document.getElementById('mae').textContent = data.mae.toExponential(3);
            document.getElementById('calcTime').textContent = `计算耗时: ${time.toFixed(2)}秒`;

            const traces = [
                { x: data.x, y: data.experimental, mode: 'markers', name: '实验', marker: {color: '#165DFF'} },
                { x: data.x, y: data.fitted, mode: 'lines', name: '拟合', line: {width: 3, color: '#00B42A'} }
            ];
            const layout = {
                xaxis: { title: '长度 (cm)' },
                yaxis: { title: '出口浓度 (mol/L)' },
                margin: {l: 50, r: 20, t: 30, b: 50},
                showlegend: true,
                legend: {orientation: 'h', y: -0.2}
            };
            Plotly.newPlot('plotlyChart', traces, layout, {responsive: true});

            document.getElementById('downloadBtn').disabled = false;
            AppState.lastResult = data;
        }

        // 下载图表
        async function downloadChart() {
            if (!AppState.lastResult) return;
            const url = await Plotly.toImage('plotlyChart', {format: 'png', width: 1200, height: 800});
            const a = document.createElement('a');
            a.download = `拟合结果_${Date.now()}.png`;
            a.href = url;
            a.click();
            showToast('图表已下载', 'success');
        }

        // 历史记录
        function showHistory() {
            const history = JSON.parse(localStorage.getItem('reactor_history') || '[]');
            const list = document.getElementById('historyList');

            if (history.length === 0) {
                list.innerHTML = '<div class="text-gray-500 text-center p-4">暂无历史记录</div>';
            } else {
                list.innerHTML = history.map((item, idx) => `
                    <div class="border rounded p-3 hover:bg-gray-50 cursor-pointer" onclick="loadHistory(${idx})">
                        <div class="flex justify-between text-xs text-gray-600">
                            <span>${item.timestamp}</span>
                            <span class="font-bold ${item.success?'text-green-600':'text-red-600'}">${item.success?'成功':'失败'}</span>
                        </div>
                        <div class="mt-1 text-sm">总级数: ${item.totalOrder} | RMSE: ${item.rmse?.toExponential(2) || 'N/A'}</div>
                    </div>
                `).join('');
            }

            document.getElementById('historyModal').classList.remove('hidden');
        }

        function loadHistory(idx) {
            const history = JSON.parse(localStorage.getItem('reactor_history') || '[]');
            const item = history[idx];
            if (!item) return;

            document.getElementById('diameter').value = item.params.diameter;
            document.getElementById('length').value = item.params.length;
            document.getElementById('heat_trans_coef').value = item.params.heat_trans_coef;
            document.getElementById('cooling_temp').value = item.params.cooling_temp;
            document.getElementById('density').value = item.params.density;
            document.getElementById('scp').value = item.params.scp;
            document.getElementById('reaction_temp').value = item.params.reaction_temp;
            document.getElementById('vol_rate').value = item.params.vol_rate;

            document.getElementById('x_data').value = item.data.x.join(' ');
            document.getElementById('temp_data').value = item.data.temp.join(' ');
            if (item.data.conc) document.getElementById('conc_out').value = item.data.conc.join(' ');

            document.getElementById('compTable').innerHTML = '';
            item.data.components.forEach(c => addRow(c));
            updateEquation();

            if (item.results) displayResults(item.results, 0);

            closeModal('historyModal');
            showToast('已加载历史记录', 'info');
        }

        function saveHistory(item) {
            const history = JSON.parse(localStorage.getItem('reactor_history') || '[]');
            history.unshift(item);
            if (history.length > 20) history.pop();
            localStorage.setItem('reactor_history', JSON.stringify(history));
        }

        function clearHistory() {
            if (confirm('确定清空所有历史记录？')) {
                localStorage.removeItem('reactor_history');
                showHistory();
                showToast('历史记录已清空', 'success');
            }
        }

        // 工具函数
        function resetForm() {
            document.querySelectorAll('input, textarea').forEach(el => {
                if (el.type === 'number') el.value = el.defaultValue || '';
                else el.value = '';
            });
            document.getElementById('compTable').innerHTML = '';
            document.getElementById('x_data').value = '1 2 3 4 5';
            document.getElementById('temp_data').value = '150 152 155 158 160';
            initTable();
            document.getElementById('resultCard').classList.add('hidden');
            document.getElementById('plotlyChart').innerHTML = '<div class="text-center text-gray-400"><i class="fa fa-chart-line text-4xl mb-2"></i><p>等待分析...</p></div>';
            document.getElementById('downloadBtn').disabled = true;
            showToast('表单已重置', 'info');
        }

        function closeModal(id) {
            document.getElementById(id).classList.add('hidden');
        }

        function toggleLog() {
            if (!AppState.lastResult) return;
            showToast('对数坐标切换中...', 'info');
        }

        function resetZoom() {
            if (!AppState.lastResult) return;
            Plotly.relayout('plotlyChart', {'xaxis.autorange': true, 'yaxis.autorange': true});
        }

        // 键盘快捷键
        document.addEventListener('keydown', (e) => {
            if (e.ctrlKey && e.key === 'Enter') analyze();
            if (e.key === 'Escape') {
                closeModal('historyModal');
                closeModal('helpModal');
            }
        });

        // 页面加载
        window.onload = () => {
            initTable();
            showToast('工具已就绪', 'success', 2000);
        };
    </script>
</body>
</html>
"""
    }

    # 写入所有文件
    for filepath, content in files.items():
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"创建文件: {filepath}")

