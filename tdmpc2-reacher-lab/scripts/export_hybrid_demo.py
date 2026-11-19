"""Reference-guided TD-MPC2 demo with scripted low-contact pushing and retreat.

This is a hybrid demonstration, not a pure learned-policy evaluation.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from _paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--seed', type=int, default=210)
    parser.add_argument('--height', type=float, default=.025)
    parser.add_argument('--cap', type=float, default=.15)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = Path(args.run)
    if not run.is_absolute():
        run = ROOT / 'runs' / run
    settings = json.loads((run / 'settings.json').read_text())
    os.environ.setdefault('MUJOCO_GL', settings['render_backend'])
    os.environ['COFFEE_VIDEO_FLIP_VERTICAL'] = '1'
    import numpy as np
    import torch
    from coffee_lab.upstream import activate_source
    activate_source()
    from coffee_lab.config import agent_config
    from coffee_lab.environment import CoffeePushEnv
    from coffee_lab.evaluation import action_for
    from coffee_lab.io import append_csv, write_json
    from coffee_lab.randomness import seed_all
    from coffee_lab.stability import PlacementEpisode, parameters
    from tdmpc2 import TDMPC2
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    seed_all(args.seed + 1_000_000)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    env = CoffeePushEnv(settings, args.seed, render=args.video)
    try:
        cfg = agent_config(settings, env, out)
        agent = TDMPC2(cfg)
        checkpoint = run / 'checkpoints/best.pt'
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        sidecar = json.loads(checkpoint.with_suffix('.json').read_text())
        if sidecar['sha256'] != digest:
            raise RuntimeError('Checkpoint checksum mismatch.')
        agent.load(torch.load(checkpoint, weights_only=True, map_location='cpu'))
        seed_all(args.seed + 1_000_000)
        obs, _ = env.reset()
        statehash = hashlib.sha256(np.asarray(obs, dtype=np.float32).tobytes()).hexdigest()
        initial = env.scene()
        initial_cup = np.array(initial['cup'])
        target = np.array(initial['target'])
        direction = target[:2] - initial_cup[:2]
        direction /= np.linalg.norm(direction)
        phase, phase_steps, learned_steps = 'learned_approach', 0, 0
        placement = PlacementEpisode(parameters(settings)['hold_steps'])
        previous = np.zeros(3)
        withdraw_anchor = None
        context = nullcontext(None)
        if args.video:
            import imageio.v2 as imageio
            context = imageio.get_writer(str(out / 'hybrid_demo.mp4'), fps=40)
        def frame(writer):
            if writer is None:
                return
            from PIL import Image, ImageDraw
            image = Image.fromarray(env.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, 38), fill=(20, 20, 20))
            draw.text((8, 4), 'HYBRID: TD-MPC2 + scripted contact / retreat', fill='white')
            draw.text((8, 20), f'Phase: {phase}', fill='white')
            scene = env.scene()
            error = np.linalg.norm(np.asarray(scene['cup'])[:2] - np.asarray(scene['target'])[:2])
            draw.rectangle((0, image.height - 22, image.width, image.height), fill=(20, 20, 20))
            draw.text((8, image.height - 17), f'XY error: {error*100:.1f} cm | Tilt: {env._tilt:.1f} deg', fill='white')
            writer.append_data(np.asarray(image))
        with context as writer:
            frame(writer)
            for step in range(1, settings['max_episode_steps'] + 1):
                executed = phase
                scene = env.scene()
                cup, tcp = np.array(scene['cup']), np.array(scene['tcp'])
                distance = np.linalg.norm(cup[:2] - target[:2])
                tilt = env._tilt
                raw = np.full(4, np.nan)
                desired = tcp.copy()
                grip = 1.
                if phase == 'learned_approach':
                    raw = action_for(agent, obs, step == 1, 'mpc')
                    learned_steps += 1
                    command = raw[:3].copy()
                    # Keep learned approach above contact until the reference
                    # alignment phase, rather than allowing a hit on the rim.
                    command[2] = max(command[2], 8 * (initial_cup[2] + .14 - tcp[2]))
                    if phase_steps >= 39:
                        phase, phase_steps = 'align', -1
                else:
                    behind = cup[:2] - direction * .055
                    if phase == 'align':
                        desired = np.r_[behind, initial_cup[2] + .14]
                        if np.linalg.norm(tcp - desired) < .012:
                            phase, phase_steps = 'lower', -1
                    elif phase == 'lower':
                        desired = np.r_[behind, initial_cup[2] + args.height]
                        if np.linalg.norm(tcp - desired) < .009:
                            phase, phase_steps = 'push', -1
                    elif phase == 'push':
                        # Cartesian reference dominates the contact phase.
                        # This contribution is deliberately labelled scripted.
                        axis = target[:2] - cup[:2]
                        axis /= max(np.linalg.norm(axis), 1e-8)
                        desired = np.r_[cup[:2] + axis * .008, initial_cup[2] + args.height]
                        if tilt > 10:
                            desired[:2] = cup[:2] - axis * .035
                        if distance < .018 and tilt < 10:
                            withdraw_anchor = tcp.copy()
                            phase, phase_steps = 'withdraw', -1
                    elif phase == 'withdraw':
                        desired = withdraw_anchor + np.r_[-direction * .045, .015]
                        if phase_steps >= 24:
                            withdraw_anchor = desired.copy()
                            phase, phase_steps = 'lift', -1
                    elif phase == 'lift':
                        grip = -1.
                        desired = withdraw_anchor + np.array([0., 0., .12])
                        if np.linalg.norm(tcp - desired) < .015:
                            withdraw_anchor = desired.copy()
                            phase, phase_steps = 'hold', -1
                    elif phase == 'hold':
                        grip = -1.
                        desired = withdraw_anchor
                    command = 12 * (desired - tcp)
                cap = args.cap if phase == 'push' else .5
                if phase == 'push':
                    cap *= min(1., max(.3, distance / .08))
                norm = np.linalg.norm(command)
                command *= min(1., cap / max(norm, 1e-8))
                command = previous + np.clip(command - previous, -.045, .045)
                previous = command.copy()
                action = np.r_[command, grip].astype(np.float32)
                obs, reward, term, trunc, info = env.step(action)
                metrics = info['placement']
                placement.add(metrics)
                append_csv(out / 'trajectory.csv', {
                    'step': step, 'phase': executed, **metrics,
                    **{f'action_{j}': float(x) for j, x in enumerate(action)},
                    **{f'mpc_action_{j}': float(x) for j, x in enumerate(raw)},
                    **{f'{k}_{a}': float(v) for k, values in env.scene().items() for a, v in zip('xyz', values)},
                })
                frame(writer)
                phase_steps += 1
                if term or trunc:
                    break
        summary = {'controller': 'TD-MPC2 approach + scripted contact reference, speed/tilt guard and retreat',
                   'pure_learned_policy': False, 'scene_seed': args.seed, 'checkpoint_sha256': digest,
                   'checkpoint_step': sidecar['step'], 'learned_action_steps': learned_steps,
                   'scripted_steps': step - learned_steps, 'steps': step, 'final_phase': phase,
                   'initial_state_sha256': statehash, 'contact_height_m': args.height,
                   'normalized_push_cap': args.cap, 'video_fps': 40, 'control_dt_s': info['control_dt_s'],
                   **placement.summary()}
        write_json(out / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
        print(f'OUTPUT: {out}', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
