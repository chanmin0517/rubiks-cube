import json
from .common import prepare


def main():
    report = prepare()
    print(json.dumps({'training_executed': False, 'differences': report['differences'],
                      'suites': report['suites']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
