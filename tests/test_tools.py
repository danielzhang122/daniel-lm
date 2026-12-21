import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
from dialogue import encode_messages,chat_prompt,rag_user_message,RAG_NOT_FOUND
import random
import prepare_dialogue
import library
import sample_store
from verify_bundle import verify


def tokenizer():
    t=Tokenizer(models.BPE(unk_token='<unk>'))
    t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder=decoders.ByteLevel()
    t.train_from_iterator(['Hello world.\nTitle\nElectricity runs through wires.'],
        trainers.BpeTrainer(vocab_size=300,special_tokens=['<unk>','<eos>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return t


class ToolTests(unittest.TestCase):
    def test_assistant_mask_and_end_of_turn(self):
        tok=tokenizer()
        user=[{'role':'user','content':'Hello'}]
        messages=user+[{'role':'assistant','content':'Hello world.'}]
        prefix,_=encode_messages(tok,user)
        ids,labels=encode_messages(tok,messages)
        self.assertTrue(all(v==-100 for v in labels[:len(prefix)]))
        self.assertEqual(labels[-1],tok.token_to_id('<eos>'))
        self.assertEqual(len(ids),len(labels))
        self.assertTrue(any(v!=-100 for v in labels))

    def test_prepare_caps_unanswerable_share_in_train_only(self):
        from unittest import mock
        rows=lambda n,tag:[dict(id=f'{tag}{i}',title=f'T{i%5}',context=f'Passage {tag}{i}. Electricity runs through wires.',
                                question=f'Question {tag}{i}?',answers=dict(text=[] if i%2 else ['wires'],answer_start=[]))
                           for i in range(n)]  # half unanswerable
        squad={'train':rows(200,'t'),'validation':rows(60,'v')}
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(prepare_dialogue,'HfApi') as api, \
                mock.patch.object(prepare_dialogue,'hf_hub_download',return_value=str(Path(temp)/'card.md')), \
                mock.patch.object(prepare_dialogue,'load_dataset',return_value=squad):
            api.return_value.dataset_info.return_value.sha='abc'
            (Path(temp)/'card.md').write_text('card')
            tok=tokenizer();tok.save(str(Path(temp)/'tok.json'))
            def run(name,share):
                out=Path(temp)/name
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare_dialogue.prepare(Path(temp)/'tok.json',out,0,10_000,rag_examples=60,rag_val=40,unanswerable_share=share)
                meta=json.loads((out/'metadata.json').read_text())
                return meta,[json.loads(l) for l in (out/'val.jsonl').read_text(encoding='utf-8').splitlines()]
            meta,val=run('capped',0.2)
            c=meta['counts']['squad_v2']
            self.assertEqual((c['train'],c['val'],meta['unanswerable_share']),(60,40,0.2))
            self.assertLessEqual(c['unanswerable_train'],0.2*60)
            self.assertGreaterEqual(c['unanswerable_train'],0.2*60-1)
            self.assertEqual(c['unanswerable_val'],sum(not r['answerable'] for r in val))
            self.assertGreater(c['unanswerable_val'],10)  # val keeps the natural (here 50%) mix
            meta,_=run('natural',None)
            self.assertGreater(meta['counts']['squad_v2']['unanswerable_train'],20)

    def test_rag_examples_label_only_the_answer_and_keep_the_real_passage(self):
        tok=tokenizer()
        rows=[dict(id=str(i),title=f'T{i%3}',context=f'Passage {i} text. Electricity runs through wires.',question=f'Q{i}?',
                   answers=dict(text=['wires'] if i%2 else [],answer_start=[0] if i%2 else [])) for i in range(12)]
        made=list(prepare_dialogue.squad_conversations(rows,12,random.Random(0)))
        self.assertEqual(len(made),12)
        for messages,extra in made:
            row=rows[int(extra['squad_id'])]
            self.assertIn(row['context'],messages[0]['content'])
            self.assertTrue(messages[0]['content'].endswith('Question: '+row['question']))
            reply=messages[1]['content']
            if extra['answerable']:
                n=int(reply.split('[')[1].split(']')[0])
                self.assertIn(f'[{n}] {row["title"]}: {row["context"]}',messages[0]['content'])
            else:
                self.assertEqual(reply,RAG_NOT_FOUND)
            ids,labels=prepare_dialogue.encode(tok,messages,10_000)
            prompt,_=encode_messages(tok,messages[:1])
            self.assertTrue(all(v==-100 for v in labels[:len(prompt)]))
            self.assertEqual(tok.decode([v for v in labels if v!=-100][:-1]),reply)

    def test_over_long_conversations_are_dropped_not_cut(self):
        tok=tokenizer()
        messages=[dict(role='user',content=rag_user_message([dict(title='T',text='word '*400)],'Q?')),
                  dict(role='assistant',content='Hello world.')]
        self.assertIsNone(prepare_dialogue.encode(tok,messages,64))
        self.assertIsNotNone(prepare_dialogue.encode(tok,messages,100_000))

    def test_chat_trims_old_turns_and_preserves_latest(self):
        tok=tokenizer()
        latest=[{'role':'user','content':'Hello'}]
        expected=chat_prompt(tok,latest,100)
        long=[{'role':'user','content':'old '*100},{'role':'assistant','content':'old answer'}]+latest
        self.assertEqual(chat_prompt(tok,long,len(expected)),expected)
        with self.assertRaises(ValueError): chat_prompt(tok,latest,1)

    def test_library_resume_and_search(self):
        tok=tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();db=root/'library.sqlite'
            tok.save(str(data/'tokenizer.json'))
            sources=[dict(id='1',title='Title',url='https://en.wikipedia.org/wiki/Title'),dict(id='2',title='Hello',url='https://en.wikipedia.org/wiki/Hello')]
            packed={'train':[],'val':[]}
            for s in sources:
                split='val' if int(hashlib.sha256(s['id'].encode()).hexdigest()[:8],16)%100==0 else 'train'
                packed[split]+=tok.encode(s['title']+'\nElectricity runs through wires.').ids+[tok.token_to_id('<eos>')]
            # memmap needs nonempty files; unused validation tokens do not affect this small fixture.
            for split in packed: np.array(packed[split] or [tok.token_to_id('<eos>')],dtype='<u2').tofile(data/(split+'.bin'))
            (data/'sources.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in sources))
            (data/'metadata.json').write_text(json.dumps({'tokenizer_sha256':hashlib.sha256((data/'tokenizer.json').read_bytes()).hexdigest()}))
            library.build(data,db,1);self.assertEqual(library.status(db)['articles'],1)
            library.build(data,db,3);self.assertEqual(library.status(db)['articles'],2)
            self.assertTrue(library.status(db)['complete'])
            hits=library.search('electricity',db)
            self.assertEqual(len(hits),2)
            self.assertIn('wires',library.article(hits[0]['id'],db)['body'])
            self.assertEqual(library.search('" OR *',db),[])

    def test_library_adds_a_second_dataset_and_retrieves_passages(self):
        tok=tokenizer()
        def dataset(root,name,articles,extra):
            data=root/name;data.mkdir();tok.save(str(data/'tokenizer.json'))
            packed={'train':[],'val':[]}
            for s,body in articles:
                split='val' if int(hashlib.sha256(s['id'].encode()).hexdigest()[:8],16)%100==0 else 'train'
                packed[split]+=tok.encode(s['title']+'\n\n'+body).ids+[tok.token_to_id('<eos>')]
            for split in packed: np.array(packed[split] or [tok.token_to_id('<eos>')],dtype='<u2').tofile(data/(split+'.bin'))
            (data/'sources.jsonl').write_text(''.join(json.dumps(s)+'\n' for s,_ in articles))
            (data/'metadata.json').write_text(json.dumps({'tokenizer_sha256':hashlib.sha256((data/'tokenizer.json').read_bytes()).hexdigest(),**extra}))
            return data
        para='Electricity runs through copper wires in houses and is measured in watts by the meter.'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);db=root/'library.sqlite'
            first=dataset(root,'a',[(dict(id='1',title='Copper wires',url='u1'),'Intro text that is long enough to count as a paragraph here, describing the subject in general terms.\n\n'+para)],{'n':1})
            second=dataset(root,'b',[(dict(id='2',title='Electricity',url='u2'),'Electricity is the flow of charge through wires, and it powers lights in every house.\n\nIn 1752 Benjamin Franklin flew a kite in a storm to show that lightning is a form of electricity.')],{'n':2})
            library.build(first,db,0);library.build(second,db,0)
            st=library.status(db);self.assertEqual((st['articles'],st['complete'],st['datasets']),(2,True,2))
            library.build(second,db,0);self.assertEqual(library.status(db)['articles'],2)  # resuming adds nothing
            hits=library.passages('What is electricity?',k=2,path=db)
            self.assertEqual(hits[0]['title'],'Electricity')  # exact title match ranks first
            self.assertEqual([p['title'] for p in hits],['Electricity','Copper wires'])  # a one-word title keeps other articles
            mixed=library.passages('flow of charge through copper',k=3,path=db)  # no title named: several articles
            self.assertEqual({p['title'] for p in mixed},{'Copper wires','Electricity'})
            best=library.passages('copper wires meter',k=1,path=db)
            self.assertEqual(best[0]['title'],'Copper wires')
            self.assertIn('copper',best[0]['text'])
            both=library.passages('copper wires meter',k=3,path=db)  # best paragraph, then the top article's opening one
            # "copper wires" names the article in two words, so Electricity (which mentions wires) is left out
            self.assertEqual([(p['title'],p['text'][:5]) for p in both],[('Copper wires','Elect'),('Copper wires','Intro')])
            self.assertEqual(len(library.passages('copper wires meter',k=1,path=db)),1)
            self.assertEqual(library.passages('the of and',path=db),[])
            overlap=dataset(root,'c',[(dict(id='1',title='Copper wires',url='u1'),'Duplicate article text that should be refused.')],{'n':3})
            with self.assertRaisesRegex(ValueError,'already in the library'): library.build(overlap,db,0)

    def test_wikitext_to_text_keeps_prose_and_drops_markup(self):
        from prepare_wikidump import wikitext_to_text
        source=("{{Infobox city|name=Paris}}\n"
                "'''Paris''' ({{IPA|fr|pari}}) is the [[capital city|capital]] of [[France]].<ref>{{cite web|url=x}}</ref>\n"
                "[[File:Paris.jpg|thumb|A view]]\n"
                '{| class="wikitable"\n| a || b\n|}\n'
                "== History ==\nIt was founded long ago.\n[[Category:Cities]]")
        text=wikitext_to_text(source)
        self.assertIn('Paris is the capital of France.',text)
        self.assertIn('History',text);self.assertIn('It was founded long ago.',text)
        for junk in ('Infobox','cite','thumb','wikitable','Category','()',"'''",'[['):
            self.assertNotIn(junk,text)

    def test_wikitext_to_text_keeps_values_written_with_templates(self):
        from prepare_wikidump import wikitext_to_text
        source=("The '''Eiffel Tower''' ({{IPA|fr|tuʁ ɛfɛl}}; {{lang|fr|Tour Eiffel}}) is {{convert|330|m|ft}} tall, "
                "and {{cvt|5|to|10|C}} warmer. It was named a "
                "''{{lang|fr|monument historique}}'' in {{start date|1964|5|12}}, {{as of|2026|lc=y}}.{{Infobox x|a=1}}")
        text=wikitext_to_text(source)
        self.assertIn('The Eiffel Tower (Tour Eiffel) is 330 m tall',text)
        self.assertIn('330 m tall, and 5 to 10 °C warmer',text)
        self.assertIn('named a monument historique in 12 May 1964, as of 2026.',text)
        for junk in ('IPA','Infobox','{{',';'):
            self.assertNotIn(junk,text)
        nested=wikitext_to_text('The wall is {{nowrap|{{convert|5|m}}}} high, built {{circa|{{date|1900}}}}. '
                                '{{Infobox x|a={{convert|1|m}}}}Rest.')
        self.assertEqual(nested,'The wall is 5 m high, built c. 1900. Rest.')

    def test_combine_datasets_joins_splits_and_checks_tokenizer(self):
        from combine_datasets import combine
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def make(name,train,val,tok_bytes=b'{"tok": 1}'):
                d=root/name;d.mkdir()
                (d/'tokenizer.json').write_bytes(tok_bytes)
                np.asarray(train,dtype='<u2').tofile(d/'train.bin');np.asarray(val,dtype='<u2').tofile(d/'val.bin')
                (d/'metadata.json').write_text(json.dumps({'dataset':name,'vocab_size':300,'tokens':{'train':len(train),'val':len(val)},
                    'tokenizer_sha256':hashlib.sha256(tok_bytes).hexdigest()}))
                return d
            a,b=make('a',[1,2,3],[4]),make('b',[5,6],[7,8])
            meta=combine([a,b],root/'ab')
            self.assertEqual(np.fromfile(root/'ab'/'train.bin',dtype='<u2').tolist(),[1,2,3,5,6])
            self.assertEqual(np.fromfile(root/'ab'/'val.bin',dtype='<u2').tolist(),[4,7,8])
            self.assertEqual(meta['tokens'],{'train':5,'val':3})
            self.assertEqual([s['dataset'] for s in meta['sources']],['a','b'])
            other=make('c',[1],[2],tok_bytes=b'{"tok": 2}')
            with self.assertRaises(SystemExit): combine([a,other],root/'ac')
            with self.assertRaises(SystemExit): combine([a,b],root/'ab')  # output not empty

    def test_val_loss_is_repeatable_and_checks_tokenizer(self):
        import torch
        from model import GPT
        from val_loss import val_loss
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);d=root/'data';d.mkdir()
            np.random.default_rng(0).integers(0,300,2000).astype('<u2').tofile(d/'val.bin')
            (d/'metadata.json').write_text(json.dumps({'tokenizer_sha256':'abc'}))
            torch.manual_seed(0);model=GPT(vocab_size=300,context=16,width=32,layers=1,heads=2)
            torch.save({'config':model.config,'model':model.state_dict(),'step':5,'data':{'tokenizer_sha256':'abc'}},root/'ck.pt')
            first=val_loss(root/'ck.pt',d,blocks=6,batch=4)
            self.assertEqual(first,val_loss(root/'ck.pt',d,blocks=6,batch=4))
            self.assertEqual(first['step'],5)
            self.assertTrue(4<first['loss']<8)  # near ln(300)=5.7 for an untrained model
            (d/'metadata.json').write_text(json.dumps({'tokenizer_sha256':'other'}))
            with self.assertRaises(SystemExit): val_loss(root/'ck.pt',d)

    def test_checkpoint_replace_waits_for_a_reader(self):
        import threading,time
        from training_utils import replace_checkpoint
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dest=root/'latest.pt';new=root/'latest.tmp'
            dest.write_bytes(b'old');new.write_bytes(b'new')
            reader=dest.open('rb')  # another program reading the old checkpoint
            threading.Timer(0.5,reader.close).start()
            started=time.perf_counter()
            replace_checkpoint(new,dest,tries=50,wait=0.05)
            self.assertEqual(dest.read_bytes(),b'new')
            self.assertFalse(new.exists())
            if __import__('os').name=='nt':  # only Windows blocks replacing an open file
                self.assertGreater(time.perf_counter()-started,0.4)
            new.write_bytes(b'newer')
            with dest.open('rb'):
                if __import__('os').name=='nt':
                    with self.assertRaises(PermissionError): replace_checkpoint(new,dest,tries=2,wait=0.01)

    def test_checkpoint_is_flushed_to_disk_before_it_replaces_the_old_one(self):
        from unittest import mock
        from training_utils import replace_checkpoint
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dest=root/'latest.pt';new=root/'latest.tmp'
            dest.write_bytes(b'old');new.write_bytes(b'new')
            def flushed(fd): self.assertEqual(dest.read_bytes(),b'old')  # must happen before the swap
            with mock.patch('os.fsync',side_effect=flushed) as sync:
                replace_checkpoint(new,dest)
            sync.assert_called_once()
            self.assertEqual(dest.read_bytes(),b'new')

    def test_eval_rag_scores_replies(self):
        from eval_rag import score,summarize
        ex=lambda answers,target:{'answerable':bool(answers),'answers':answers,
                                  'messages':[{'role':'user','content':'q'},{'role':'assistant','content':target}]}
        found=score('It was the Denver Broncos [2].',ex(['Denver Broncos'],'Denver Broncos [2].'))
        self.assertEqual(found,dict(answerable=True,false_not_found=False,answer_found=True,right_passage=True))
        wrong=score("The passages don’t say.",ex(['1964'],'1964 [1].'))  # curly apostrophe still counts
        self.assertEqual((wrong['answer_found'],wrong['right_passage'],wrong['false_not_found']),(False,False,True))
        self.assertTrue(score("the passages don't say",ex([],RAG_NOT_FOUND))['says_not_found'])
        self.assertFalse(score('Paris [1].',ex([],RAG_NOT_FOUND))['says_not_found'])
        self.assertEqual(summarize([found,wrong,score('x',ex([],RAG_NOT_FOUND))]),
                         dict(answerable=2,unanswerable=1,answer_found_pct=50.0,right_passage_pct=50.0,
                              says_not_found_pct=0.0,false_not_found_pct=50.0))

    def test_eval_rag_runs_on_a_tiny_checkpoint(self):
        import torch
        from model import GPT
        from eval_rag import evaluate
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);tok=tokenizer();tok.save(str(root/'tokenizer.json'))
            digest=hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest()
            rows=[]
            for i,(answers,target) in enumerate([(['wires'],'wires [1].'),([],RAG_NOT_FOUND),(['Hello'],'Hello [1].')]):
                messages=[{'role':'user','content':rag_user_message([{'title':'Title','text':'Electricity runs through wires.'}],'Hello?')},
                          {'role':'assistant','content':target}]
                ids,labels=encode_messages(tok,messages)
                rows.append(dict(ids=ids,labels=labels,messages=messages,source='squad_v2',answerable=bool(answers),answers=answers))
            rows.append(dict(ids=rows[0]['ids'],labels=rows[0]['labels'],messages=rows[0]['messages'],source='smol'))
            (root/'val.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            (root/'metadata.json').write_text(json.dumps({'tokenizer_sha256':digest}))
            torch.manual_seed(0);model=GPT(vocab_size=tok.get_vocab_size(),context=128,width=32,layers=1,heads=2)
            for phase in ('pretrain','dialogue'):
                torch.save({'config':model.config,'model':model.state_dict(),'step':7,'phase':phase,
                            'data':{'tokenizer_sha256':digest}},root/f'{phase}.pt')
            base=evaluate(root/'pretrain.pt',root,questions=5,tokens=4,log=lambda *_:None)
            self.assertEqual(base['val_examples'],3)  # SQuAD rows only
            self.assertNotIn('questions',base)        # no replies from a model that hasn't learned turns
            self.assertTrue(3<base['answer_loss']<9)
            chat=evaluate(root/'dialogue.pt',root,questions=5,tokens=4,samples=1,log=lambda *_:None)
            self.assertEqual(chat['answer_loss'],base['answer_loss'])
            self.assertEqual((chat['questions'],chat['answerable'],chat['unanswerable'],len(chat['samples'])),(3,2,1,1))
            self.assertEqual(chat,evaluate(root/'dialogue.pt',root,questions=5,tokens=4,samples=1,log=lambda *_:None)|{'seconds':chat['seconds']})
            short=GPT(vocab_size=tok.get_vocab_size(),context=8,width=32,layers=1,heads=2)
            torch.save({'config':short.config,'model':short.state_dict(),'step':7,
                        'data':{'tokenizer_sha256':digest}},root/'short.pt')
            with self.assertRaisesRegex(SystemExit,'context'): evaluate(root/'short.pt',root,log=lambda *_:None)
            (root/'metadata.json').write_text(json.dumps({'tokenizer_sha256':'other'}))
            with self.assertRaises(SystemExit): evaluate(root/'dialogue.pt',root,log=lambda *_:None)

    def test_samples_and_export_checksums(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            sample_store.save('full','Hi',{'step':10,'text':'Hi there'},path=root/'samples.sqlite')
            self.assertEqual(sample_store.recent(root/'samples.sqlite')[0]['result']['step'],10)
            (root/'weights').write_bytes(b'test')
            (root/'manifest.json').write_text(json.dumps({'sha256':{'weights':hashlib.sha256(b'test').hexdigest()}}))
            self.assertEqual(verify(root),1)
            (root/'weights').write_bytes(b'changed')
            with self.assertRaises(ValueError): verify(root)


if __name__=='__main__': unittest.main()
