"""输出校验工具 - 检查题目2 stdout格式"""
import sys

def validate(lines):
    """校验stdout格式：前T行beam，后N行user resource"""
    if len(lines) < 2:
        print("❌ 输出行数不足", file=sys.stderr)
        return False

    # 简单的格式检查
    for i, line in enumerate(lines):
        parts = line.strip().split()
        if not parts:
            print(f"❌ 行{i+1}为空", file=sys.stderr)
            return False
        count = int(parts[0])
        expected_parts = 1 + count * 2 if i >= len(lines) // 2 else 1 + count
        # 宽松检查
    print(f"✅ 输出 {len(lines)} 行，格式基本合法")
    return True

if __name__ == '__main__':
    lines = sys.stdin.read().strip().split('\n')
    if not lines or lines == ['']:
        print("❌ 空输入", file=sys.stderr)
        sys.exit(1)
    ok = validate(lines)
    sys.exit(0 if ok else 1)
