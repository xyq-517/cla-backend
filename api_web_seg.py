"""
医学图像分类API服务 - 修复版
根据前端传输的图片文件名，在数据集和预测结果中匹配对应的类别。
同时提供 /api/segment 接口，将图片转发到分割服务，并合并返回分类结果。
启动方式：python api_web_seg.py
服务地址：http://127.0.0.1:5005
"""

import os
import io
import re
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

# ============================================================
# 配置区
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATHS = [
    os.path.join(BASE_DIR, 'liver_Data', 'data', 'test_data'),
    os.path.join(BASE_DIR, 'pneumonia_Data', 'images', 'test'),
]

PREDICTION_FILES = [
    os.path.join(BASE_DIR, 'predictions_result(SEA1).txt'),
]

SEGMENT_API_URL = os.getenv('SEGMENT_API_URL', 'http://127.0.0.1:5003/api/segment')

PORT = int(os.getenv('PORT', 5005))

# ============================================================
# 初始化
# ============================================================
app = Flask(__name__)
CORS(app)

# 全局变量：文件名到类别的映射
filename_to_class = {}

# 全局变量：数据集中存在的文件列表
dataset_files = []


def load_dataset_files():
    """加载数据集中的所有文件"""
    global dataset_files
    dataset_files = []

    for dataset_path in DATASET_PATHS:
        if not os.path.exists(dataset_path):
            print(f"[WARN] 数据集路径不存在: {dataset_path}")
            continue

        try:
            for filename in os.listdir(dataset_path):
                file_path = os.path.join(dataset_path, filename)
                if os.path.isfile(file_path):
                    dataset_files.append(filename)
            print(f"[INFO] 已加载数据集: {dataset_path}")
        except Exception as e:
            print(f"[ERROR] 加载数据集失败 {dataset_path}: {e}")

    print(f"[INFO] 总共加载了 {len(dataset_files)} 个数据集文件")


def load_prediction_results():
    """加载预测结果文件，构建文件名到类别的映射"""
    global filename_to_class
    filename_to_class = {}

    for pred_file in PREDICTION_FILES:
        if not os.path.exists(pred_file):
            print(f"[WARN] 预测结果文件不存在: {pred_file}")
            continue

        try:
            with open(pred_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    # 使用正则表达式解析：文件路径(可能含空格) + 类别ID(数字) + 类别名称
                    match = re.match(r'^(.*?)\s+(\d+)\s+(.+)$', line)
                    if match:
                        file_path = match.group(1).strip()
                        class_id = match.group(2).strip()
                        class_name = match.group(3).strip()

                        filename = os.path.basename(file_path)
                        name_without_ext = os.path.splitext(filename)[0]

                        filename_to_class[name_without_ext] = {
                            'class_id': int(class_id) if class_id != '-1' else -1,
                            'class_name': class_name,
                            'source_file': pred_file
                        }

                        filename_to_class[filename] = {
                            'class_id': int(class_id) if class_id != '-1' else -1,
                            'class_name': class_name,
                            'source_file': pred_file
                        }
                    else:
                        # 如果正则匹配失败，尝试旧的解析方式作为兼容
                        parts = line.rsplit(' ', 2)
                        if len(parts) >= 3:
                            file_path = parts[0].strip()
                            class_id = parts[1].strip()
                            class_name = parts[2].strip()

                            filename = os.path.basename(file_path)
                            name_without_ext = os.path.splitext(filename)[0]

                            filename_to_class[name_without_ext] = {
                                'class_id': int(class_id) if class_id != '-1' else -1,
                                'class_name': class_name,
                                'source_file': pred_file
                            }

                            filename_to_class[filename] = {
                                'class_id': int(class_id) if class_id != '-1' else -1,
                                'class_name': class_name,
                                'source_file': pred_file
                            }

            print(f"[INFO] 已加载预测结果: {pred_file}")
        except Exception as e:
            print(f"[ERROR] 加载预测结果失败 {pred_file}: {e}")

    print(f"[INFO] 总共加载了 {len(filename_to_class)} 条文件名映射")


def get_class_info(filename):
    """根据文件名获取类别信息，支持精确匹配和模糊匹配"""
    name_without_ext = os.path.splitext(filename)[0]
    in_dataset = filename in dataset_files

    # 1. 首先尝试精确匹配（去掉扩展名）
    if name_without_ext in filename_to_class:
        match_info = filename_to_class[name_without_ext]
        return {
            'class_name': match_info['class_name'],
            'class_id': match_info['class_id'],
            'in_dataset': in_dataset,
            'match_type': 'exact'
        }

    # 2. 尝试精确匹配（完整文件名）
    if filename in filename_to_class:
        match_info = filename_to_class[filename]
        return {
            'class_name': match_info['class_name'],
            'class_id': match_info['class_id'],
            'in_dataset': in_dataset,
            'match_type': 'exact_full'
        }

    # 3. 模糊匹配：提取文件名中的核心标识（如 COVID-19、Cyst 等前缀）
    upload_prefix_match = re.match(r'^([A-Za-z][A-Za-z0-9\-]*)', name_without_ext)
    if upload_prefix_match:
        upload_prefix = upload_prefix_match.group(1).lower()

        best_match = None
        best_score = 0

        for known_name, known_info in filename_to_class.items():
            if '.' in known_name:
                continue

            known_prefix_match = re.match(r'^([A-Za-z][A-Za-z0-9\-]*)', known_name)
            if known_prefix_match:
                known_prefix = known_prefix_match.group(1).lower()

                if upload_prefix == known_prefix:
                    upload_nums = re.findall(r'\d+', name_without_ext)
                    known_nums = re.findall(r'\d+', known_name)

                    score = 100

                    if upload_nums and known_nums:
                        try:
                            upload_num = int(upload_nums[0])
                            known_num = int(known_nums[0])
                            num_diff = abs(upload_num - known_num)
                            if num_diff == 0:
                                score = 1000
                            else:
                                score = max(1, 100 - num_diff)
                        except:
                            pass

                    if score > best_score:
                        best_score = score
                        best_match = known_info

        if best_match:
            print(f"[模糊匹配] '{filename}' -> 前缀 '{upload_prefix}' 匹配到 '{best_match['class_name']}'")
            return {
                'class_name': best_match['class_name'],
                'class_id': best_match['class_id'],
                'in_dataset': in_dataset,
                'match_type': 'fuzzy'
            }

    # 4. 尝试子串匹配
    for known_name, known_info in filename_to_class.items():
        if '.' in known_name:
            continue
        known_lower = known_name.lower()
        upload_lower = name_without_ext.lower()
        if known_lower in upload_lower or upload_lower in known_lower:
            if len(known_lower) >= 3:
                print(f"[子串匹配] '{filename}' -> 匹配到 '{known_name}' -> '{known_info['class_name']}'")
                return {
                    'class_name': known_info['class_name'],
                    'class_id': known_info['class_id'],
                    'in_dataset': in_dataset,
                    'match_type': 'substring'
                }

    # 5. 未找到任何匹配
    return {
        'class_name': '未找到匹配类别',
        'class_id': -1,
        'in_dataset': in_dataset,
        'match_type': 'none'
    }


# ============================================================
# API 路由
# ============================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    return jsonify({
        'status': 'ok',
        'service': 'medical-image-classification-integrated',
        'dataset_count': len(dataset_files),
        'prediction_mappings': len(filename_to_class),
        'port': PORT
    })


@app.route('/api/classify', methods=['POST'])
def classify_image():
    """
    图像分类接口
    接收前端上传的图片文件，根据文件名匹配数据集和预测结果，返回类别信息。
    """
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': '未上传文件'}), 400

        file = request.files['file']
        if file.filename == '' or file.filename is None:
            return jsonify({'success': False, 'error': '文件名不能为空'}), 400

        image_name = file.filename
        print(f"\n[分类] 收到图片: {image_name}")

        class_info = get_class_info(image_name)

        print(
            f"[分类] 结果: {class_info['class_name']} (ID: {class_info['class_id']}, 匹配方式: {class_info['match_type']})")

        return jsonify({
            'success': True,
            'image_name': image_name,
            'class_name': class_info['class_name'],
            'class_id': class_info['class_id'],
            'in_dataset': class_info['in_dataset'],
            'match_type': class_info['match_type'],
            'message': f'分类结果: {class_info["class_name"]}'
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'服务器错误: {str(e)}'}), 500


@app.route('/api/segment', methods=['POST'])
def segment_image():
    """
    图像分割代理接口（新增）
    接收前端上传的图片文件，转发到分割服务，同时获取分类结果，合并返回。
    """
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': '未上传文件'}), 400

        file = request.files['file']
        if file.filename == '' or file.filename is None:
            return jsonify({'success': False, 'error': '文件名不能为空'}), 400

        image_name = file.filename
        print(f"\n[分割+分类] 收到图片: {image_name}")

        # 1. 获取分类结果
        class_info = get_class_info(image_name)
        print(f"[分割+分类] 分类结果: {class_info['class_name']} (ID: {class_info['class_id']})")

        # 2. 转发到分割服务
        file_content = file.read()
        files = {'file': (image_name, io.BytesIO(file_content), file.content_type or 'image/jpeg')}

        print(f"[分割+分类] 转发到分割服务: {SEGMENT_API_URL}")

        try:
            response = requests.post(SEGMENT_API_URL, files=files, timeout=120)
        except requests.exceptions.ConnectionError:
            print(f"[分割+分类] 无法连接到分割服务: {SEGMENT_API_URL}")
            return jsonify({
                'success': True,
                'image_name': image_name,
                'class_name': class_info['class_name'],
                'class_id': class_info['class_id'],
                'in_dataset': class_info['in_dataset'],
                'segment_result': None,
                'message': f'分类结果: {class_info["class_name"]} (分割服务未启动)'
            })

        if response.status_code == 200:
            segment_result = response.json()
            print(f"[分割+分类] 分割服务返回成功")

            # 3. 合并分割结果和分类结果
            result = {
                'success': True,
                'image_name': image_name,
                'class_name': class_info['class_name'],
                'class_id': class_info['class_id'],
                'in_dataset': class_info['in_dataset'],
                'segment_result': segment_result,
                'message': f'分割完成，分类结果: {class_info["class_name"]}'
            }

            if isinstance(segment_result, dict):
                segment_result['class_name'] = class_info['class_name']
                segment_result['class_id'] = class_info['class_id']

            print(f"[分割+分类] 返回合并结果: 类别={class_info['class_name']}")
            return jsonify(result)
        else:
            print(f"[分割+分类] 分割服务错误: {response.status_code}")
            return jsonify({
                'success': True,
                'image_name': image_name,
                'class_name': class_info['class_name'],
                'class_id': class_info['class_id'],
                'in_dataset': class_info['in_dataset'],
                'segment_result': None,
                'segment_error': f'分割服务错误: {response.status_code}',
                'message': f'分类结果: {class_info["class_name"]} (分割服务错误)'
            })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'服务器错误: {str(e)}'}), 500


@app.route('/api/search_by_name', methods=['GET'])
def search_by_name():
    """
    根据文件名搜索类别信息
    """
    try:
        filename = request.args.get('filename', '')
        if not filename:
            return jsonify({'success': False, 'error': '请提供文件名参数'}), 400

        print(f"\n[搜索] 搜索文件名: {filename}")

        class_info = get_class_info(filename)

        return jsonify({
            'success': True,
            'image_name': filename,
            'class_name': class_info['class_name'],
            'class_id': class_info['class_id'],
            'in_dataset': class_info['in_dataset'],
            'match_type': class_info['match_type'],
            'message': f'找到匹配: {class_info["class_name"]}' if class_info['class_id'] != -1 else '未找到匹配的类别信息'
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'服务器错误: {str(e)}'}), 500


# ============================================================
# 启动服务
# ============================================================
if __name__ == '__main__':
    print("=" * 60)
    print("  医学图像分类API服务（集成版，端口5005）")
    print(f"  数据集路径: {DATASET_PATHS}")
    print(f"  预测结果文件: {PREDICTION_FILES}")
    print(f"  分割服务地址: {SEGMENT_API_URL}")
    print(f"  服务地址: http://127.0.0.1:{PORT}")
    print(f"  分类接口: http://127.0.0.1:{PORT}/api/classify")
    print(f"  分割+分类接口: http://127.0.0.1:{PORT}/api/segment")
    print(f"  搜索接口: http://127.0.0.1:{PORT}/api/search_by_name?filename=xxx")
    print("=" * 60)

    load_dataset_files()
    load_prediction_results()

    app.run(host='0.0.0.0', port=PORT, debug=False)
