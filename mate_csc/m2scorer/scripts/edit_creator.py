#!/usr/bin/python

import sys
import levenshtein
from getopt import getopt
from util import paragraphs
from util import smart_open
from levenshtein import equals_ignore_whitespace_casing
from levenshtein import levenshtein_matrix, edit_graph, merge_graph, transitive_arcs
import levenshtein


def full_to_half(text):
    result = []
    for char in text:
        code = ord(char)
        # 全角字母A-Z (0xFF21-0xFF3A) → 半角 (0x41-0x5A)
        if 0xFF21 <= code <= 0xFF3A:
            result.append(chr(code - 0xFEE0))
        # 全角字母a-z (0xFF41-0xFF5A) → 半角 (0x61-0x7A)
        elif 0xFF41 <= code <= 0xFF5A:
            result.append(chr(code - 0xFEE0))
        # 全角数字0-9 (0xFF10-0xFF19) → 半角 (0x30-0x39)
        elif 0xFF10 <= code <= 0xFF19:
            result.append(chr(code - 0xFEE0))
        else:
            if char == 12288:
                pass
            else:
                result.append(char)
    return ''.join(result)

def print_usage():
    print("Usage: m2scorer.py [OPTIONS] source target")
    print("where")
    print("  source          -   the source input")
    print("  target          -   the target side of a parallel corpus or a system output")

    print("OPTIONS")
    print("  -v    --verbose                   	-  print verbose output")
    print("        --very_verbose              	-  print lots of verbose output")
    print("        --max_unchanged_words N     	-  Maximum unchanged words when extraction edit. Default 0.")
    print("        --ignore_whitespace_casing  	-  Ignore edits that only affect whitespace and caseing. Default no.")
    print("        --output  	                  -  The output file. Otherwise, it prints to standard output ")


max_unchanged_words=0
beta = 0.5
ignore_whitespace_casing= False
verbose = False
very_verbose = False
output = None
opts, args = getopt(sys.argv[1:], "v", ["max_unchanged_words=", "beta=", "verbose", "ignore_whitespace_casing", "very_verbose", "output="])
#print opts
for o, v in opts:
    if o in ('-v', '--verbose'):
        verbose = True
    elif o == '--very_verbose':
        very_verbose = True
    elif o == '--max_unchanged_words':
        max_unchanged_words = int(v)
    elif o == '--beta':
        beta = float(v)
    elif o == '--ignore_whitespace_casing':
        ignore_whitespace_casing = True
    elif o == '--output':
        output = v
    else:
        print("Unknown option :", o)
        print_usage()
        
PUN_EN2ZH_DICT = {",": "，", ";": "；", "!": "！", "?": "？", ":": "：",
                  "(": "（", ")": "）", "_": "—"}
def transfor_english_symbol_to_chinese(text, kv_dict=PUN_EN2ZH_DICT):
        """   将英文标点符号转化为中文标点符号, 位数不能变防止pos_id变化   """
        for k, v in kv_dict.items():  # 英文替换
            text = text.replace(k, v)
        if text and text[-1] == ".":  # 最后一个字符是英文.
            text = text[:-1] + "。"

        if text and "\"" in text:  # 双引号
            index_list = [i.start() for i in re.finditer("\"", text)]
            if index_list:
                for idx, index in enumerate(index_list):
                    symbol = "“" if idx % 2 == 0 else "”"
                    text = text[:index] + symbol + text[index + 1:]

        if text and "'" in text:  # 单引号
            index_list = [i.start() for i in re.finditer("'", text)]
            if index_list:
                for idx, index in enumerate(index_list):
                    symbol = "‘" if idx % 2 == 0 else "’"
                    text = text[:index] + symbol + text[index + 1:]
        return text

# starting point
def proc(file='test15'):
        
    source_tar_file = f'./datasets/csc/sighan2015/{file}.txt'
    output = f'./datasets/csc/sighan2015/{file}.m2.txt'
    
    write_output = sys.stdout
    if output:
        write_output = open(output, 'w', encoding='utf-8')


    # read the input files
    fr = open(source_tar_file, 'r', encoding='utf-8')

    count = 0
    print("Process line by line: ",)
    for line in fr:
        if count % 1000 == 0:
            print(count,)
        count += 1
        line = full_to_half(line)
        line = transfor_english_symbol_to_chinese(line)
        source, candidate = line.strip().split('\t')
        candidate_tok = list(candidate)
        source_tok = list(source)
        #lmatrix, backpointers = levenshtein_matrix(source_tok, candidate_tok)
        lmatrix1, backpointers1 = levenshtein_matrix(source_tok, candidate_tok, 1, 1, 1)
        lmatrix2, backpointers2 = levenshtein_matrix(source_tok, candidate_tok, 1, 1, 2)

        #V, E, dist, edits = edit_graph(lmatrix, backpointers)
        V1, E1, dist1, edits1 = edit_graph(lmatrix1, backpointers1)
        V2, E2, dist2, edits2 = edit_graph(lmatrix2, backpointers2)

        V, E, dist, edits = merge_graph(V1, V2, E1, E2, dist1, dist2, edits1, edits2)
        V, E, dist, edits = transitive_arcs(V, E, dist, edits, max_unchanged_words, very_verbose)

        # print the source sentence and target sentence
        # S = source, T = target
        print("S {0}".format(source),file=write_output)
        if verbose:
            print("T {0}".format(candidate), file=write_output)

        # Find the shortest path with an empty gold set
        gold = []
        localdist = levenshtein.set_weights(E, dist, edits, gold, verbose, very_verbose)
        editSeq = levenshtein.best_edit_seq_bf(V, E, localdist, edits, very_verbose)
        if ignore_whitespace_casing:
            editSeq = filter(lambda x : not equals_ignore_whitespace_casing(x[2], x[3]), editSeq)

        for ed in list(reversed(editSeq)):
            # Only print those "changed" edits
            if ed[2] != ed[3]:
                # Print the edits using format: A start end|||origin|||target|||anno_ID
                # At the moment, the annotation ID is always 0
                # print "A {0} {1}|||{2}|||{3}|||{4}".format(ed[0], ed[1], ed[2], ed[3], 0)
                print("A {0} {1}|||{2}|||{3}|||{4}|||{5}|||{6}".format(ed[0], ed[1], "UNK", ed[3], 'REQUIRED', '-NONE-', 0), file=write_output)
        print("", file=write_output)


    print("Done!")
    if output:
        write_output.close()

for file in ['test_c2k']:
    proc(file)
