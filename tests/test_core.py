import copy
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
import torch
from tinyloop.models import DiT
from tinyloop.model_loading import initialize_student
from tinyloop.architecture import LoopConfig, load_architecture, read_yaml
from tinyloop.schedules import learning_rate, make_scheduler
from tinyloop.training import DistillationTrainer
from tinyloop.loop_search import HardConcreteConfig, configure_search_model
from tinyloop.loop_search_selection import BestArchitectureTracker, export_best_architecture
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def tiny_teacher():
    torch.manual_seed(71)
    m=DiT(input_size=4,patch_size=2,in_channels=4,hidden_size=32,depth=4,num_heads=4,num_classes=10)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad: p.normal_(0,.04)
    return m


def tiny_arch():
    return LoopConfig((0,3),True,((0,2),(3,3)),True,'zero',((0,1),(2,3)),'fp64')


def recovery_config(): return read_yaml(ROOT/'configs/official/recovery_100ep.yaml')


class CoreTests(unittest.TestCase):
    def test_official_configs(self):
        a=load_architecture(ROOT/'configs/official/architecture.yaml')
        self.assertEqual(a.original_layer_ids,(0,2,4,6,8,10,13,14,16,18,20,23,24,26))
        self.assertEqual(len(a.original_layer_ids),14)
        self.assertEqual([a.executions_for(i) for i in a.original_layer_ids],[2]*13+[3])
        self.assertEqual(a.attention_precision,'fp64')
        prune=read_yaml(ROOT/'configs/official/prune.yaml'); loop=read_yaml(ROOT/'configs/official/loop.yaml')
        self.assertEqual((prune['training']['epochs'],loop['training']['epochs'],recovery_config()['training']['epochs']),(1,1,100))
        self.assertEqual(prune['training']['global_batch_size'],128)
        self.assertEqual(prune['selection']['tau'],[4.,.1]); self.assertEqual(prune['selection']['scaling'],[100.,100.])
        self.assertEqual((prune['lora']['rank'],prune['lora']['alpha']),(8,16))
        self.assertEqual(recovery_config()['feature_kd']['weight'],.01)
        with torch.device('meta'):
            model=DiT(depth=14,hidden_size=1152,patch_size=2,num_heads=16,input_size=32,num_classes=1000)
            model.configure_loop(a)
        self.assertEqual(sum(p.numel() for p in model.parameters()),340490912)

    def test_mapping_sharing_strict_load(self):
        teacher=tiny_teacher(); a=tiny_arch(); student=initialize_student(teacher,a)
        for name,v in student.state_dict().items():
            if name.startswith('loop_conditions.'):
                self.assertTrue(torch.equal(v,torch.zeros_like(v))); continue
            source=name
            if name.startswith('blocks.'):
                _,i,suffix=name.split('.',2); source=f'blocks.{a.original_layer_ids[int(i)]}.{suffix}'
            self.assertTrue(torch.equal(v,teacher.state_dict()[source]),source)
            self.assertNotEqual(v.data_ptr(),teacher.state_dict()[source].data_ptr())
        self.assertEqual(len(student.loop_conditions),5)
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        self.assertFalse(student.pos_embed.requires_grad)
        before={n:id(p) for n,p in student.named_parameters()}; counts=[0,0]
        handles=[b.register_forward_hook(lambda m,x,y,k=i: counts.__setitem__(k,counts[k]+1)) for i,b in enumerate(student.blocks)]
        student(torch.randn(2,4,4,4),torch.tensor([10,20]),torch.tensor([1,2]))
        self.assertEqual(counts,[2,3]); self.assertEqual(before,{n:id(p) for n,p in student.named_parameters()})
        for h in handles: h.remove()
        initialize_student(tiny_teacher(),a).load_state_dict(student.state_dict(),strict=True)
        self.assertTrue(all(b.attn.fp64_attention for b in student.blocks))
        self.assertTrue(all(not b.attn.fp64_attention for b in teacher.blocks))

    def test_lr_boundaries_and_resume(self):
        for step,expected in [(0,2e-4),(300240,2e-4),(400320,1.1e-4),(500400,2e-5)]:
            self.assertAlmostEqual(learning_rate(step,5004),expected,places=14)
        self.assertLess(abs(learning_rate(300241,5004)-2e-4),1e-13)
        cfg=recovery_config()['training']
        for resume_at in [119,121]:
            p=torch.nn.Parameter(torch.tensor(1.)); opt=torch.optim.AdamW([p],lr=2e-4); sched=make_scheduler(opt,2,cfg)
            for step in range(resume_at):
                self.assertAlmostEqual(opt.param_groups[0]['lr'],learning_rate(step,2),places=14)
                p.grad=torch.tensor(.3); opt.step(); sched.step()
            state=copy.deepcopy((p.detach(),opt.state_dict(),sched.state_dict()))
            q=torch.nn.Parameter(state[0].clone()); opt2=torch.optim.AdamW([q],lr=2e-4); sched2=make_scheduler(opt2,2,cfg)
            opt2.load_state_dict(state[1]); sched2.load_state_dict(state[2])
            for step in range(resume_at,resume_at+3):
                self.assertEqual(sched2.last_epoch,step)
                for param,optimizer,scheduler in [(p,opt,sched),(q,opt2,sched2)]:
                    param.grad=torch.tensor(.3); optimizer.step(); scheduler.step()
                self.assertTrue(torch.equal(p,q)); self.assertEqual(sched.get_last_lr(),sched2.get_last_lr())

    def test_objective_backward_ema_checkpoint_resume(self):
        a=tiny_arch(); teacher=tiny_teacher(); student=initialize_student(teacher,a)
        cfg=recovery_config(); trainer=DistillationTrainer(student,teacher,a,cfg,2,'cpu')
        x=torch.randn(2,4,4,4); y=torch.tensor([1,2]); before=copy.deepcopy(trainer.ema.state_dict())
        terms=trainer.train_batch(x,y); trainer.batch_in_epoch=1
        torch.testing.assert_close(terms['loss'],.1*terms['gt']+.9*terms['kd_loss']+.01*terms['feat_loss'])
        self.assertIn('vb',terms); self.assertIn('vb_kd',terms)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None))
        for n,p in trainer.ema.named_parameters():
            torch.testing.assert_close(p,before[n]*.9999+dict(student.named_parameters())[n]*.0001)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.pt'; trainer.save(path)
            uninterrupted=trainer.train_batch(x,y); expected=copy.deepcopy(student.state_dict())
            t2=tiny_teacher(); s2=initialize_student(t2,a); resumed=DistillationTrainer(s2,t2,a,cfg,2,'cpu')
            resumed.restore(path); actual=resumed.train_batch(x,y)
            torch.testing.assert_close(uninterrupted['loss'],actual['loss'],rtol=0,atol=0)
            for n,p in s2.state_dict().items(): torch.testing.assert_close(p,expected[n],rtol=0,atol=0)
            self.assertEqual(resumed.steps,2); self.assertEqual(resumed.scheduler.last_epoch,2); resumed.close()
        trainer.close()

    def test_search_gates_best_model_export(self):
        topology=replace(tiny_arch(),enabled=False,execution_counts=(),condition_enabled=False,attention_precision='native')
        teacher=tiny_teacher(); student=initialize_student(teacher,topology)
        configure_search_model(student,topology,hard_concrete=HardConcreteConfig(init_logit=.5))
        architecture=student.loop_search_architecture
        gates=architecture.sample_execution_gates(torch.tensor([[.99,.01,.99],[.99,.99,.99]]))
        self.assertTrue(torch.all(gates[:,1:]<=gates[:,:-1])); gates.sum().backward()
        self.assertTrue(torch.isfinite(architecture.logits.grad).all())
        cfg=read_yaml(ROOT/'configs/official/loop.yaml')
        trainer=DistillationTrainer(student,teacher,topology,cfg,1,'cpu',search=True)
        self.assertTrue(torch.isfinite(trainer.train_batch(torch.randn(2,4,4,4),torch.tensor([1,2]))['loss']).all())
        tracker=BestArchitectureTracker()
        with torch.no_grad(): architecture.logits.fill_(-10)
        self.assertTrue(tracker.consider(1.,student,epoch=1,step=1))
        with torch.no_grad(): architecture.logits.fill_(10)
        self.assertFalse(tracker.consider(2.,student,epoch=1,step=2))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'architecture.yaml'
            out=export_best_architecture(path,topology,tracker,max_loop_count=4,condition_enabled=True)
            self.assertEqual(out['loop_search_result']['weights_source'],'model')
            exported=load_architecture(path)
            self.assertEqual(sum(exported.executions_for(i) for i in exported.original_layer_ids),2)
            self.assertEqual(out['summary']['total_executions'],2); initialize_student(tiny_teacher(),exported)
        trainer.close()

    def test_mask_formula(self):
        from tinyloop.feature_kd import compute_masked_feature_kd
        s=torch.randn(2,4,32,requires_grad=True); t=torch.randn_like(s); t[0,0,0]=100
        loss,_=compute_masked_feature_kd(s,t)
        var,mean=torch.var_mean(t,dim=(1,2),keepdim=True); mask=(t-mean).abs()<2*var.sqrt()
        reference=((s-t).square()*mask).sum()/(mask.sum().to(s.dtype)+1e-8)
        torch.testing.assert_close(loss,reference,rtol=0,atol=0); loss.backward(); self.assertEqual(s.grad[0,0,0],0)


if __name__=='__main__': unittest.main()
