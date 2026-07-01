"""提交打包脚本 - 校验编码/结构/行数后打包ZIP"""
import os, sys, csv, zipfile, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def validate_results_csv(path):
    """校验results.csv：UTF-8-SIG编码、含表头、KPI≥0"""
    with open(path, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        header = next(reader)
        expected_header = ['时间','小区名称','小区上行平均激活用户数',
                          '小区下行平均激活用户数','下行平均使用的PRB个数','上行平均使用的PRB个数']
        if header != expected_header:
            raise ValueError(f"表头不匹配: {header}")
        rows = list(reader)
        print(f"  results.csv: {len(rows)} 行预测")
        for i, row in enumerate(rows):
            for j in range(2, 6):
                val = float(row[j])
                if val < 0:
                    raise ValueError(f"行{i+2} KPI{j-1}为负: {val}")
    print("  [OK] results.csv 校验通过")

def validate_zip_structure(zip_path):
    """校验ZIP无嵌套目录"""
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = zf.namelist()
        for name in names:
            if name.startswith('Huawei_contest/') or name.startswith('submit/'):
                raise ValueError(f"ZIP含嵌套目录: {name}")
            if '/' in name and not name.startswith('model/'):
                raise ValueError(f"ZIP含非model子目录: {name}")
        # 检查必需文件
        required = ['model/main.py', 'model/function.py', 'results.csv',
                    'main.cpp', 'function.cpp', 'function.h']
        for req in required:
            if req not in names:
                raise ValueError(f"ZIP缺少必需文件: {req}")
    print(f"  [OK] ZIP结构校验通过 ({len(names)} 文件)")

def pack():
    """打包submit.zip — 从实际项目位置收集文件"""
    os.chdir(ROOT)
    submit_zip = os.path.join(ROOT, 'submit.zip')

    # 源文件映射: (zip内路径, 实际路径)
    file_map = [
        # Problem 1: model/ directory
        ('model/main.py', 'p1_predict/model/main.py'),
        ('model/function.py', 'p1_predict/model/function.py'),
        # Problem 1: results
        ('results.csv', 'p1_predict/results.csv'),
        # Problem 2: C++ files
        ('main.cpp', 'p2_schedule/main.cpp'),
        ('function.cpp', 'p2_schedule/function.cpp'),
        ('function.h', 'p2_schedule/function.h'),
    ]

    # Add model/*.npy and model/*.json
    for ext in ['*.npy', '*.json']:
        for f in glob.glob(os.path.join(ROOT, 'p1_predict/model', ext)):
            basename = os.path.basename(f)
            file_map.append((f'model/{basename}', f'p1_predict/model/{basename}'))

    print("=== 提交前校验 ===")

    # 校验 results.csv
    results_path = os.path.join(ROOT, 'p1_predict/results.csv')
    if os.path.exists(results_path):
        validate_results_csv(results_path)
    else:
        raise FileNotFoundError(f"results.csv not found at {results_path}")

    # 校验题目2编译
    print("  校验题目2编译...")
    import subprocess
    cpp_dir = os.path.join(ROOT, 'p2_schedule')
    result = subprocess.run(
        ['g++', '-O2', '-std=c++17', '-Wall', '-o', 'test_solver_check',
         'main.cpp', 'function.cpp'],
        cwd=cpp_dir, capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"  编译错误:\n{result.stderr}")
        raise RuntimeError("题目2编译失败")
    # Clean up
    test_exe = os.path.join(cpp_dir, 'test_solver_check')
    if os.path.exists(test_exe + '.exe'):
        os.remove(test_exe + '.exe')
    elif os.path.exists(test_exe):
        os.remove(test_exe)
    print("  [OK] 编译通过")

    # 打包ZIP
    print(f"\n=== 打包 submit.zip ===")
    with zipfile.ZipFile(submit_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for zip_path, actual_path in file_map:
            full_path = os.path.join(ROOT, actual_path)
            if os.path.exists(full_path):
                zf.write(full_path, zip_path)
                print(f"  添加: {zip_path} ({os.path.getsize(full_path)} bytes)")
            else:
                print(f"  [WARN] 跳过(不存在): {actual_path}")

    # 校验ZIP
    print(f"\n=== ZIP校验 ===")
    validate_zip_structure(submit_zip)

    zip_size = os.path.getsize(submit_zip)
    print(f"\n[OK] 打包完成: {submit_zip} ({zip_size} bytes)")
    print("可以提交到平台了!")

if __name__ == '__main__':
    pack()
