"""Извлечение сущностей и связей из чанка. Требование FR-1."""
import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

TABLES = '''
    Существующие типы сущностей и их примеры:
    | Тип сущности  | Как записывается имя            | Пример        |
    | ------------- | ------------------------------- | ------------- |
    | ProductLine   | название линейки	              | Арктика       |
    | Model	        | код модели	                  | AR-210        |
    | Component	    | название узла строчными буквами | пусковое реле |
    | Part	        | номер детали	                  | P-1042        |
    | ErrorCode	    | код ошибки	                  | E-17          |
    | Procedure	    | номер регламента	              | SP-104        |
    | Supplier	    | название поставщика	          | КомпрессорМаш |

    Существующие связи:
    | Тип связи	  | От кого к кому         | Смысл                                      |
    |  ---------- | ---------------------- | ------------------------------------------ |
    | BELONGS_TO  | Model -> ProductLine   | модель входит в линейку                    |
    | HAS_PART    | Model -> Part          | в модели установлена деталь                |
    | IS_A        | Part -> Component      | деталь является узлом этого вида           |
    | INDICATES   | ErrorCode -> Component | ошибка указывает на отказ узла             |
    | FIXED_BY    | ErrorCode -> Procedure | ошибка устраняется по регламенту           |
    | REPLACED_BY | Part -> Part           | деталь снята с производства и заменена     |
    | SUPPLIED_BY | Part -> Supplier       | деталь поставляет поставщик                |
    | FAILED      | Model -> Component     | в отчёте о ремонте зафиксирован отказ узла |
'''

def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: запрос к модели, разбор JSON, проверки по тексту чанка и словарю
        # Очень бесит что структура в messages нигде не описана нормально в проекте и пришлось 
        # её искать на хаггингфейс странице самой нейронки [1]
    sys_prompt = '''
    Твоя задача выделить сущности и связи чанка строго по схеме графа.
    Существующие типы сущностей и их примеры:
    | Тип сущности  | Как записывается имя            | Пример        |
    | ------------- | ------------------------------- | ------------- |
    | ProductLine   | название линейки	              | Арктика       |
    | Model	        | код модели	                  | AR-210        |
    | Component	    | название узла строчными буквами | пусковое реле |
    | Part	        | номер детали	                  | P-1042        |
    | ErrorCode	    | код ошибки	                  | E-17          |
    | Procedure	    | номер регламента	              | SP-104        |
    | Supplier	    | название поставщика	          | КомпрессорМаш |

    Существующие связи:
    | Тип связи	  | От кого к кому         | Смысл                                      |
    |  ---------- | ---------------------- | ------------------------------------------ |
    | BELONGS_TO  | Model -> ProductLine   | модель входит в линейку                    |
    | HAS_PART    | Model -> Part          | в модели установлена деталь                |
    | IS_A        | Part -> Component      | деталь является узлом этого вида           |
    | INDICATES   | ErrorCode -> Component | ошибка указывает на отказ узла             |
    | FIXED_BY    | ErrorCode -> Procedure | ошибка устраняется по регламенту           |
    | REPLACED_BY | Part -> Part           | деталь снята с производства и заменена     |
    | SUPPLIED_BY | Part -> Supplier       | деталь поставляет поставщик                |
    | FAILED      | Model -> Component     | в отчёте о ремонте зафиксирован отказ узла |
    
    Ответ возвращай в формате JSON: сущность и связь по примеру. 
    Без повторений внутри одного сообщения.


    '''
    exa_inp = '''Сервисный бюллетень SB-2025-01.

    Деталь P-1046 (вентилятор испарителя) снята с производства. Вместо неё устанавливается 
    деталь P-1046B.

    Поставщик детали P-1046B – «ВентПром». Детали взаимозаменяемы по посадочным местам и 
    разъёмам, доработка оборудования не требуется.'''
    exa_ans = '''{ "entities": [ { "type": "Part", "name": "P-1046B" }, 
    { "type": "Supplier", "name": "ВентПром" }, { "type": "Part", "name": "P-1046" } ], 
    "relations": [ { "subject_type": "Part", "subject": "P-1046", "type": "REPLACED_BY", 
    "object_type": "Part", "object": "P-1046B" }, { "subject_type": "Part", 
    "subject": "P-01046B", "type": "SUPPLIED_BY", "object_type": "Supplier", 
    "object": "ВентПром" } ]'''
    # sys_prompt = 'say hi'
    # Это где-то уже был готовый мне вывелось в процессе дебага, видимо где-то в тестах
    # Типы сщуностей: ENTITY_TYPES
    messages = [
        { 'role': 'system',    'content': sys_prompt },
        { 'role': 'user',      'content': exa_inp    },
        { 'role': 'assistant', 'content': exa_ans    },
        { 'role': 'user',      'content': chunk.text },
    ]
    failed = 0
    print('достаем чанк', chunk.chunk_id)
    max_tokens = 1724
    for _ in range(2):
        try:
            res = llm.chat(messages=messages, 
                           json_schema=EXTRACTION_SCHEMA,
                           max_tokens=max_tokens)
            res = json.loads(res.content)
            vocab= vocabulary()
            dropped = 0
            entities = []
            codes = find_codes(chunk.text)
            for entity in res['entities']:
                nm = canonical_name(entity['type'], entity['name'], vocab)
                if nm is None: 
                        # название которого нет в справочнике
                    dropped += 1
                elif entity['type'] in CODE_TYPES and nm not in codes:
                        # кода нету в чанке
                    dropped += 1
                elif entity['type'] not in ENTITY_TYPES:
                        # неизвестный тип энтиты
                    dropped += 1
                else:
                    entities.append(Entity(type=entity['type'], name=nm))
            relations = []
            for relation in res['relations']:
                sub_nm = canonical_name(relation['subject_type'], relation['subject'], vocab)
                obj_nm = canonical_name(relation['object_type'], relation['object'], vocab)
                if sub_nm is None or obj_nm is None:
                    # названия нету в справочнике
                    dropped += 1
                elif (relation['subject_type'] in CODE_TYPES and sub_nm not in codes) or \
                        (relation['object_type'] in CODE_TYPES and obj_nm not in codes):
                    # кода нету в чанке
                    dropped += 1
                elif relation['subject_type'] not in ENTITY_TYPES or relation['object_type'] not in ENTITY_TYPES:
                    # неизвестный тип (мутный такой, знаете?)
                    dropped += 1
                elif relation['type'] not in RELATION_SIGNATURES.keys():
                    # тип связи тоже мутный какой-то блин
                    dropped += 1
                elif (relation['subject_type'], relation['object_type']) != RELATION_SIGNATURES[relation['type']]:
                    # типы сущностей не сходятся с типами в отношении
                    dropped += 1
                else:
                    subj = Entity(type=relation['subject_type'], name=sub_nm)
                    obj = Entity(type=relation['object_type'], name=obj_nm)
                    relations.append(Relation(type=relation['type'], subject=subj, object=obj))
        except Exception as e:
            messages.append({
                'role': 'system',
                'content': f'''При парсинге ответа возникла ошибка {e}. 
                Отправь исправленный json, который сможет распарситься'''
            })
            failed += 1
            max_tokens = 1724 # Если не хватило токенов для ответа
            print(e)
            # print(e, res)
            # Знаете бывает вайбкодинг. А я вот это называю 
        if failed == 0:
            break
    
    print('провалов', failed)

    if failed > 1:
        # Это если оба раза провалились
        return ExtractionResult( chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)

    ans = ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=entities,
        relations=relations,
        dropped=dropped
    )
    return ans

# Кажется всем требованиям удовлетворяет йипи


# СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ:
# 1. https://huggingface.co/Qwen/Qwen3-4B
