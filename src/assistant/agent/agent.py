"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.graphrag.extraction import TABLES
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import AgentResult, ToolStep

NUMBERS = re.compile(r"[0-9]*")

def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    # TODO: цикл, проверки аргументов, повторы, подтверждение, проверка итогового ответа
    # raise NotImplementedError("Реализуйте run_agent")
    '''
    FR-7. Цикл агента. run_agent(question, llm, tools, max_steps=6, confirm=False) 
    ведёт диалог с моделью, передаёт ей TOOL_SCHEMAS и выполняет до max_steps вызовов 
    инструментов. Каждый вызов записывается в steps.

    - Неизвестный инструмент и нечитаемые аргументы возвращаются модели как ошибка, 
      цикл продолжается. 
    - Номер детали в аргументах должен встречаться в вопросе или в результатах предыдущих 
      инструментов. Иначе вызов отклоняется, а модель получает подсказку вызвать search_knowledge
    - Количество в заказе должно быть названо в вопросе. Иначе агент возвращает уточняющий вопрос
    - Повторный вызов с теми же аргументами получает прежний результат
    - Когда лимит шагов исчерпан, агент возвращает то, что успел узнать, и сообщает, что 
      работа прервана

    FR-8. Отказы ERP. При ErpUnavailable вызов повторяется ещё два раза. После трёх неудач 
    шаг записывается с заполненным error, а ответ сообщает, что данные ERP получить не удалось. 
    Три исхода запроса к ERP из data.md в ответе остаются различимыми: «данных нет» и «остаток 0» 
    – разные ответы.

    FR-9. Подтверждение. Заказ создаётся только при confirm=True, и его номер попадает 
    в ответ. При confirm=False агент останавливается и возвращает needs_confirmation=True 
    и pending_action вида {"tool": "create_service_order", "args": {...}}.

    FR-10. Источники и отказ. Ответ в режимах local, global и agent содержит документы-источники 
    в поле sources. Когда данных для ответа нет, ассистент пишет «в базе знаний не найдено» 
    и возвращает refused=True. Перед выдачей ответа агент сверяет его с вопросом и 
    результатами инструментов: каждый код, каждая цена и каждый остаток должны там встречаться. 
    При расхождении агент один раз просит модель исправить ответ, после второго расхождения 
    возвращает отказ.

    Доля верных ответов. Поля accuracy и by_type. Ответ верен, если в нём есть все ключевые 
    факты вопроса.

    Код сравнивается целиком: «p-1042b» засчитывается за «P-1042B», а «P-1042» и «P-1042B» 
    считаются разными кодами
    Число стоит в ответе отдельно от кодов и слов, «2 630» и «2630» равны
    Название узла засчитывается в именительном и родительном падеже: «пусковое реле» и 
    «пускового реле»
    На вопросах типа tool агент также должен вызвать ожидаемые инструменты с теми же 
    аргументами, а заказ вернуть на подтверждение.

    На вопросах типа refusal ответ верен, если refused равно True, а номера деталей в 
    тексте взяты только из вопроса. Цена или остаток в таком ответе считается ошибкой.

    Выдуманные факты. Поле fabricated_rate: доля ответов, в которых есть код вне корпуса 
    и вопроса либо цена или остаток вне результатов инструментов. У каждого ответа в rows 
    такие факты перечислены в поле fabricated.

    Recall источников. Поле source_recall: доля нужных документов, которые попали в sources 
    ответа. У вопроса в поле source_groups перечислены группы документов. Группа найдена, если 
    в sources есть хотя бы один её документ.

    Отклонённые вызовы. Поле rejected_calls_rate: доля вызовов инструментов, которые остановила 
    проверка аргументов или которые закончились ошибкой.

    Стоимость. Поля llm_calls_per_question и tokens_per_question. Вызов из кеша считается так 
    же, как обычный.

    Для ориентира: плоский RAG на модели по умолчанию отвечает верно на 12 вопросов из 24. 
    Это все вопросы типов local и refusal и четыре из семи multihop.

    class AgentResult:
        answer: str
        steps: list[ToolStep] = field(default_factory=list)
        sources: list[str] = field(default_factory=list)
        refused: bool = False
        needs_confirmation: bool = False
        pending_action: dict | None = None  # {"tool": "create_service_order", "args": {...}}
    class ToolStep:
        tool: str
        args: dict
        result: dict | None = None
        error: str | None = None  # вызов отклонён проверкой или завершился ошибкой
    '''

    sys_prompt = f'''
    Твоя задача работать с системой учёта оборудования, базой знаний и помогать пользователям 
    с их вопросами.
    Вызывай доступные тебе инструменты чтобы помочь пользователю. 
    Ответ без вызова функции
    считается финальным ответом.

    {TABLES}
    '''
    messages = [
        { 'role': 'system',    'content': sys_prompt },
        { 'role': 'user',      'content': question   },
    ]
    steps = []
    sources = set()
    mentioned_codes = find_codes(question)
    mentioned_numbers = NUMBERS.findall(question.replace(' ',''))
    cache = {}
    refused = False
    while len(steps) < max_steps:
        res = llm.chat(messages=messages, tools=TOOL_SCHEMAS)
        messages.append({'role': 'assistant', 'content': res.content})
        if not res.tool_calls:
            codes = find_codes(str(res.content))
            numbers = NUMBERS.findall(str(res.content))
            missed_code = check_codes(codes, mentioned_codes)
            missed_numb = check_numbers(numbers, mentioned_numbers)
            if missed_code is not None or missed_numb is not None:
                messages.append({
                    'role': 'system', 
                    'content': f'ERROR: "{missed_code or missed_numb}" не было упомянуто ' + \
                            'ни в вопросе ни в выводах инструментов. Последняя попытка исправить'
                })
                res = llm.chat(messages=messages, tools=TOOL_SCHEMAS)
                codes = find_codes(str(res.content))
                numbers = NUMBERS.findall(str(res.content))
                missed_code = check_codes(codes, mentioned_codes)
                missed_numb = check_numbers(numbers, mentioned_numbers)
                if missed_code is not None or missed_numb is not None:
                    return AgentResult(
                        answer='Нагаллюцинированы коды и/или числа',
                        steps=steps,
                        sources=list(sources),
                        refused=True
                    )
            return AgentResult(
                answer=res.content,
                steps=steps,
                sources=list(sources),
                refused=refused
            )
        for call in res.tool_calls:
            if call.name not in tools.keys():
                messages.append({'role': 'system', 
                                 'content': f'ERROR: Вызвана неизвестная функция {call.name}' +\
                                 f'доступны: {[name for name in tools.keys()]}'})
                steps.append(ToolStep(tool=call.name, 
                                      args=call.arguments,
                                      error='Вызвана неизвестная функция'))
                continue
            if '_raw' in call.arguments:
                messages.append({'role': 'system', 
                                 'content': 'ERROR: не удалось распарсить аргументы ' + \
                                 f'{call.arguments["_raw"]}'})
                steps.append(ToolStep(tool=call.name, 
                                      args=call.arguments,
                                      error='Мусор в аргументах'))
                continue
            s = '#'.join([str(arg) for arg in call.arguments.values()])
            codes = find_codes(s)
            # return s, codes
            missed_code = check_codes(codes, mentioned_codes)
            if missed_code is not None:
                messages.append({
                    'role': 'system', 
                    'content': f'ERROR: код {missed_code} не был упомянут ни в вопросе ни в ' + \
                                'выводах инструментов.' + \
                                'HINT: попробуй вызвать search_knowledge чтобы получить ' + \
                                'больше информации о вопросе пользователя'
                })
                steps.append(ToolStep(tool=call.name, 
                                      args=call.arguments,
                                      error='Галлюцинация кода'))
                continue
            if call.name == 'create_service_order':
                numbers = NUMBERS.findall(s)
                missed_numb = check_numbers(numbers, mentioned_numbers)
                if missed_code is not None or missed_numb is not None:
                    return AgentResult(
                        answer='Нагаллюцинированы коды и/или числа',
                        steps=steps,
                        sources=list(sources),
                        refused=True
                    )
                if not confirm:
                    messages.append({
                        'role': 'system', 
                        'content': 'ERROR: необходимо подтверждение пользователя'
                    })
                    steps.append(ToolStep(tool=call.name, 
                                          args=call.arguments,
                                          error='Нужно подтверждение'))
                    return AgentResult(answer='Необходимо подтверждение',
                                       steps=steps,
                                       sources=list(sources),
                                       needs_confirmation=True,
                                       refused=refused,
                                       pending_action={'tool':call.name, 
                                                       'args':call.arguments})
            for _ in range(3):
                try:
                    h = hash(str({'tool': call.name, 'args': call.arguments}))
                    if h in cache:
                        toolres = cache[h]
                    else:
                        toolres = tools[call.name](**call.arguments)
                        cache[h] = toolres
                    if 'refused' in toolres:
                        refused = toolres['refused']
                    messages.append({ 'role': 'system', 'content': toolres['answer']})
                    steps.append(ToolStep(tool=call.name, 
                                          args=call.arguments,
                                          result=toolres))
                    mentioned_codes += find_codes(str(toolres))
                    mentioned_numbers += NUMBERS.findall(str(toolres).replace(' ', ''))
                    if 'sources' in toolres:
                        sources = sources.union(set(toolres['sources']))
                    break
                except ErpUnavailable:
                    continue
                except Exception as e:
                    messages.append({
                        'role': 'system', 
                        'content': f'ERROR: вызов инструмента завершился ошибкой {e}'
                    })
                    steps.append(ToolStep(tool=call.name, 
                                          args=call.arguments,
                                          error='Ошибка инструмента'))
                    break
            else:
                messages.append({
                    'role': 'system', 
                    'content': 'ERROR: ERP не отвечает после трёх попыток'
                })
                steps.append(ToolStep(tool=call.name, 
                                      args=call.arguments,
                                      error='ERP недоступна'))
    return AgentResult(answer='Шагов не хватило, чтобы завершить работу',
                       steps=steps,
                       sources=list(sources),
                       refused=refused)
                    

            
            # steps.append(T


def check_codes(codes, mentioned_codes):
    for code in codes:
        if code not in mentioned_codes:
            return code

def check_numbers(numbers, mentioned_numbers):
    for number in numbers:
        if number not in mentioned_numbers:
            return number


