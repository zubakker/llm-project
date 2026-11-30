"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json

import networkx as nx

from assistant.graphrag.extraction import TABLES
from assistant.infra.config import vocabulary
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    # raise NotImplementedError("Реализуйте local_search")
    graph = kb.graph
    undired = nx.Graph()
    undired.add_edges_from(graph.edges)

    key_ents = [f'{code_type(code)}:{code}' for code in find_codes(question)] + \
               [f'{type}:{ent}' for type, ent in find_names(question, vocabulary())]

    for key in key_ents:
        if key not in graph.nodes:
            return Answer(text=f'В вопросе есть код или название, которого нет в графе: {key}',
                          refused=True)

            
    '''
    это чисто протестировать что оно работает
    graph = nx.DiGraph()
    key_ents = ['a', 'b']
    for node in ['a', 'b', 'c', 'd', 'e']:
        graph.add_node(node, name=node)
        for s_node in ['a', 'b', 'c', 'd', 'e']:
            if s_node == node:
                continue
            graph.add_edge(node, s_node, type='REPLACED_BY', weight=1)
    '''

    facts = set()
    sources = set()
    if len(key_ents) == 1:
        facts, sources = get_neighbor_tea(graph, key_ents[0])
    else:
        for kone in key_ents:
            for ktwo in key_ents:
                if kone == ktwo:
                    continue
                try: 
                    path = nx.shortest_path(undired, kone, ktwo)
                except nx.NetworkXNoPath:
                    break
                if len(path) > 4:
                    # как будто бы логично тогда брать окрестности обеих точек
                    # но в требованиях этого не написано так что пофиг)
                    continue

                for i in range(len(path)-1):
                    node, n = path[i], path[i-1]
                    node_nm, n_nm = graph.nodes[node]['name'], graph.nodes[n]['name']
                    if (node, n) in graph.edges:
                        t = graph.edges[node, n]['type']
                        facts.add(f'{node_nm} -{t}-> {n_nm}')
                        sources = sources.union(set(graph.edges[node, n]['sources']))
                    if (n, node) in graph.edges:
                        t = graph.edges[n, node]['type']
                        facts.add(f'{n_nm} -{t}-> {node_nm}')
                        sources = sources.union(set(graph.edges[n, node]['sources']))
                    nfacts, nsources = get_neighbor_tea(graph, node, steps=3, just_repl=True)
                    facts, sources = facts.union(nfacts), sources.union(nsources)
                nfacts, nsources = get_neighbor_tea(graph, path[-1], steps=3, just_repl=True)
                facts, sources = facts.union(nfacts), sources.union(nsources)
    if len(facts) == 0:
        return Answer(text=f'Не найдено ни одного факта по упомянутым в вопросе кодам и названиям {key_ents}',
                      refused=True)
    
    n_facts = enumerate(list(facts))

    sys_prompt = f'''
    Твоя задача ответить на вопрос о конкретных сущностях по перечисленным фактам

    {TABLES}

    Факты на вход в формате:
    <номер>. <левая сущность> -<тип связи>-> <правая сущность>

    Если в фактах есть замена, ты называешь последнюю деталь цепочки
    '''
    exa_inp = '''
    Факты:
    1. P-01 -REPLACED_BY-> P-02
    2. P-02 -REPLACED_BY-> P-03

    Вопрос: На какую деталь стоит заменить P-01?
    '''
    exa_ans = 'На P-03'
    bs = '\n'
    usr_prompt = f'''
    Факты:
    {bs.join(str(num)+'. '+str(fact) for num, fact in n_facts)}

    Вопрос:
    {question}
    '''

    messages = [
        { 'role': 'system',    'content': sys_prompt },
        { 'role': 'user',      'content': exa_inp    },
        { 'role': 'assistant', 'content': exa_ans    },
        { 'role': 'user',      'content': usr_prompt },
    ]
    res = llm.chat(messages=messages).content
    sources = [x.split('#')[0] for x in sources]
    return Answer(text=res, sources=sources, facts=list(facts), refused=False)

def get_neighbor_tea(graph, node, steps=2, just_repl=False):
    node_nm = graph.nodes[node]['name']
    facts = set()
    sources = set()
    if steps == 0 or steps < -4:
        return facts, sources
    for n in nx.all_neighbors(graph, node):
        n_nm = graph.nodes[n]['name']
        if (node, n) in graph.edges:
            t = graph.edges[node, n]['type']
            if not just_repl or t == 'REPLACED_BY':
                facts.add(f'{node_nm} -{t}-> {n_nm}')
                sources = sources.union(set(graph.edges[node, n]['sources']))
        if (n, node) in graph.edges:
            t = graph.edges[n, node]['type']
            if not just_repl or t == 'REPLACED_BY':
                facts.add(f'{n_nm} -{t}-> {node_nm}')
                sources = sources.union(set(graph.edges[n, node]['sources']))
        nfacts, nsources = get_neighbor_tea(graph, n, steps=steps-1, just_repl=just_repl)
        facts, sources = facts.union(nfacts), sources.union(nsources)
        if t == 'REPLACED_BY' and just_repl:
            # я вообще думал что логично было бы цепочки replaced_by искать и для 
            # ситуации когда у нас одна нода. Уже думал, как это реализовать
            # но потом перечитал требования увидел что нет, только когда две ключевых точки
            # когда одна такого не надо. Ну окей.
            nfacts, nsources = get_neighbor_tea(graph, n, steps=steps-1, just_repl=True)
            facts, sources = facts.union(nfacts), sources.union(nsources)
    return facts, sources


'''
для справки чтобы каждый раз в schemas.ру не смотреть
class KnowledgeBase:
    graph: nx.DiGraph
    communities: list[Community]
    vocabulary: dict[str, list[str]]
    '''
'''
class Answer:
    text: str
    sources: list[str] = field(default_factory=list)  # идентификаторы документов
    facts: list[str] = field(default_factory=list)  # факты, на которые опирается ответ
    refused: bool = False  # данных нет, ассистент честно отказался
    '''


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение
    # raise NotImplementedError("Реализуйте global_search")
    sys_prompt1 = f'''
    Твоя задача дать ответ на вопрос по доступной информации и дать оценку полезности ответа 
    от 0 до 10. Если информации недостаточно то оценка 0, если абсолютно уверен что ответ
    правильный оценка 10.
    
    {TABLES}
    '''
    exa_inp1 = '''
    Информация: В модели AR-111 часто ломается узел пусковое реле. Код ошибки E-14 означает, 
    что пусковое реле сломано. Чтобы его починить необходимо заказать деталь P-222

    Вопрос: модель AR-111 сломалась. Какую деталь купить для починки?
    '''
    exa_ans1 = '{ "answer": "купите деталь P-222", "score": 9}'
    answers = []
    for cm in kb.communities:
        messages = [
            { 'role': 'system',    'content': sys_prompt1},
            { 'role': 'user',      'content': exa_inp1   },
            { 'role': 'assistant', 'content': exa_ans1   },
            { 'role': 'user',      'content': f'Информация: {cm.summary}\n\n Вопрос: {question}' },
        ]
        res = llm.chat(messages=messages, json_schema=MAP_SCHEMA).content
        try:
            parsed = json.loads(res)
        except Exception:
            continue
        if parsed['score'] > 0:
            answers.append(res)

    if len(answers) == 0:
        return Answer(text='Не удалось собрать частичные ответы', refused=True)

    sys_prompt2 = f'''
    Твоя задача дать ответ на вопрос по набору нескольких частичных ответов и их оценок 
    уверенности. 
    
    {TABLES}

    '''
    exa_inp2 = '''{"answer": "стоит купить деталь P-123", "score": 2},
    {"answer": "стоит купить деталь P-999", "score": 10}'''
    exa_ans2 = 'Лучше купить деталь P-999. Запасной вариант P-123'
    messages = [
        { 'role': 'system',    'content': sys_prompt2},
        { 'role': 'user',      'content': exa_inp2   },
        { 'role': 'assistant', 'content': exa_ans2   },
        { 'role': 'user',      'content': f"Вопрос: {question}\n\nОтветы: {','.join(answers)}" },
    ]
    res = llm.chat(messages=messages).content

    return Answer(text=res)


