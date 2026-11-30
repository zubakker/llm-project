"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
TOOL_SCHEMAS: list[dict] = [
    {
        'type': 'function',
        'function': {
            'name': 'search_knowledge',
            'description': 'Ответ на вопрос о конкретных сущностях по фактам из графа.',
            'parameters': {
                'type': 'object',
                'required': ['question'],
                'properties': {
                    'question': {'type': 'string', 
                                 'description': 'вопрос о конкретных сущностях и фактах'}
                }
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'summarize_topic',
            'description': 'Ответ на обзорный вопрос по свойствам сообщетв.',
            'parameters': {
                'type': 'object',
                'required': ['question'],
                'properties': {
                    'question': {'type': 'string', 
                                 'description': 'обзорный вопрос по свойствам сообществ'}
                }
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'check_stock',
            'description': 'Проверить остаток детали на складе и признак discontinued.',
            'parameters': {
                'type': 'object',
                'required': ['part_id', 'warehouse'],
                'properties': {
                    'part_id': {'type': 'string', 
                                'description': 'код детали'},
                    'warehouse': {'type': 'string', 
                                  'description': 'имя склада',
                                  'enum': WAREHOUSES}
                }
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_price',
            'description': 'Получить цену детали в рублях и признак discontinued.',
            'parameters': {
                'type': 'object',
                'required': ['part_id'],
                'properties': {
                    'part_id': {'type': 'string', 
                                'description': 'код детали'}
                }
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'create_service_order',
            'description': 'Заказать товар.',
            'parameters': {
                'type': 'object',
                'required': ['part_id', 'warehouse', 'qty', 'model'],
                'properties': {
                    'part_id': {'type': 'string', 
                                'description': 'код детали'},
                    'warehouse': {'type': 'string', 
                                  'description': 'имя склада'},
                    'qty': {'type': 'integer', 
                            'description': 'количество'},
                    'model': {'type': 'string', 
                              'description': 'код модели'}
                }
            }
        }
    },
]
# Схема из [2]


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP
    # raise NotImplementedError("Реализуйте build_tools")

    def search_knowledge(question):
        if not isinstance(question, str):
            return {'error': 'тип данных вопроса должен быть строкой'}

        ans = local_search(question, kb, llm)
        return {'answer':  ans.text,
                'facts':   ans.facts,
                'sources': ans.sources,
                'refused': ans.refused}
    

    def summarize_topic(question):
        if not isinstance(question, str):
            return {'error': 'тип данных вопроса должен быть строкой'}

        ans = global_search(question, kb, llm)
        return {'answer':  ans.text,
                'sources': ans.sources,
                'refused': ans.refused}


    def check_stock(part_id, warehouse):
        if not isinstance(part_id, str):
            return {'error': 'тип данных кода детали должен быть строкой'}
        if not isinstance(warehouse, str):
            return {'error': 'тип данных имени склада должен быть строкой'}
        part_id = part_id.strip()
        if '-' not in part_id or not part_id.startswith('P') or \
                not part_id.split('-')[1][:4].isdigit():
            return {'error': 'код детали должен следовать формату P-<четыре цифры>[<опционально буква>]'}
        if warehouse.strip() not in WAREHOUSES:
            return {'error': f'Имя склада должно быть из списка: {WAREHOUSES}'}
        try:
            res = erp.get_stock(part_id, warehouse)
            return {'qty': res['qty'], 'discontinued': res['discontinued']}
        except (ErpNotFound, ErpRejected) as e:
            if isinstance(e, ErpNotFound):
                return {'error': f'Не найдено: {e}'}
            if isinstance(e, ErpRejected):
                return {'error': f'Запрос отклонён: {e}'}


    def get_price(part_id):
        if not isinstance(part_id, str):
            return {'error': 'тип данных кода детали должен быть строкой'}
        part_id = part_id.strip()
        if '-' not in part_id or not part_id.startswith('P') or \
                not part_id.split('-')[1][:4].isdigit():
            return  {'error': 'код детали должен следовать формату P-<четыре цифры>[<опционально буква>]'}
        try:
            res = erp.get_price(part_id)
            return {'price_rub': res['price_rub'], 'discontinued': res['discontinued']}
        except (ErpNotFound, ErpRejected) as e:
            if isinstance(e, ErpNotFound):
                return {'error': f'Не найдено: {e}'}
            if isinstance(e, ErpRejected):
                return {'error': f'Запрос отклонён: {e}'}

    
    def create_service_order(part_id, warehouse, qty, model):
        if not isinstance(part_id, str):
            return {'error': 'тип данных кода детали должен быть строкой'}
        part_id = part_id.strip()
        if '-' not in part_id or not part_id.startswith('P') or \
                not part_id.split('-')[1][:4].isdigit():
            return  {'error': 'код детали должен следовать формату P-<четыре цифры>[<опционально буква>]'}
        if not isinstance(warehouse, str):
            return {'error': 'тип данных имени склада должен быть строкой'}
        if warehouse.strip() not in WAREHOUSES:
            return {'error': f'Имя склада должно быть из списка: {WAREHOUSES}'}
        if not isinstance(qty, int):
            return {'error': 'тип данных количества должен быть целым числом'}
        if not qty > 0:
            return {'error': 'количество должен быть больше нуля'}
        if not isinstance(model, str):
            return {'error': 'тип данных модели должен быть строкой'}
        model = model.strip()
        if '-' not in model or not model.startswith(('AR', 'BZ', 'GS')) or \
                not model.split('-')[1].isdigit():
            return  {'error': 'код детали должен следовать формату <AR/BZ/GS>-<три цифры>'}

        try:
            res = erp.create_order(part_id, warehouse, qty, model)
            return {'order_id': res['order_id']}
        except (ErpNotFound, ErpRejected) as e:
            if isinstance(e, ErpNotFound):
                return {'error': f'Не найдено: {e}'}
            if isinstance(e, ErpRejected):
                return {'error': f'Запрос отклонён: {e}'}

    
    return {'search_knowledge':     search_knowledge,
            'summarize_topic':      summarize_topic,
            'check_stock':          check_stock,
            'get_price':            get_price,
            'create_service_order': create_service_order}



# СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ
# 2. https://docs.ollama.com/capabilities/tool-calling
