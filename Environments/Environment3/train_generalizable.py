import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import matplotlib.pyplot as plt
import numpy as np
from GrapheEnvGeneralizable import SquareGraphEnvGeneralizable

class GeneralizationCallback(BaseCallback):
    """Callback qui teste périodiquement sur différentes tailles"""
    def __init__(self, check_freq: int = 5000, test_sizes=[3, 4]):
        super().__init__()
        self.check_freq = check_freq
        self.test_sizes = test_sizes
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
                
                print(f"\n{'='*70}")
                print(f"CHECKPOINT (Steps: {self.n_calls:,})")
                print(f"{'='*70}")
                print(f"Mean reward (training): {mean_reward:+8.2f}")
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    print(f"  Nouveau record!")
                
                # Test rapide de généralisation
                print(f"\n Test de généralisation:")
                for n in self.test_sizes:
                    test_env = SquareGraphEnvGeneralizable(n=n, curriculum_mode=False)
                    test_env.noise_level = 0.3
                    obs, _ = test_env.reset()
                    
                    total_reward = 0
                    for _ in range(100):  # 100 steps de test
                        action, _ = self.model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, info = test_env.step(action)
                        total_reward += reward
                        
                        if terminated or truncated:
                            break
                    
                    quality = info['quality']
                    print(f"    n={n} ({test_env.n_total_points} pts): "
                          f"Reward={total_reward:+6.1f}, Quality={quality:.3f}")
                    
                    test_env.close()
                
                print(f"{'='*70}\n")
        
        return True

def train_multi_size():
    """
    Entraîne sur PLUSIEURS tailles simultanément pour meilleure généralisation
    """
    print("\n" + "="*70)
    print("ENTRAÎNEMENT MULTI-TAILLES pour GÉNÉRALISATION")
    print("="*70)
    
    # Créer environnements de différentes tailles
    def make_env(n):
        def _init():
            return SquareGraphEnvGeneralizable(n=n, curriculum_mode=True)
        return _init
    
    # Mix de n=3 et n=4
    envs = DummyVecEnv([
        make_env(3),
        make_env(3),
        make_env(4),
    ])
    
    print("\nEnvironnements:")
    print("  - 2 × n=3 (12 points)")
    print("  - 1 × n=4 (21 points)")
    print("  → Apprentissage sur les DEUX tailles!")
    
    print("\nObservations locales:")
    print("  - Taille FIXE: 44 valeurs")
    print("  - Indépendante de n")
    print("  - Focalisée sur le point actif")
    
    # Configuration DQN
    model = DQN(
        "MlpPolicy", 
        envs, 
        verbose=1,
        learning_rate=0.0003,
        buffer_size=150000,
        learning_starts=5000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=4,
        gradient_steps=2,
        target_update_interval=2000,
        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs=dict(
            net_arch=[512, 512, 256]
        )
    )
    
    print("\n Modèle créé!")
    print(" Architecture: [512, 512, 256]")
    
    # Entraînement
    print("\n" + "="*70)
    print("DÉBUT DE L'ENTRAÎNEMENT")
    print("="*70)
    
    callback = GeneralizationCallback(check_freq=5000, test_sizes=[3, 4, 5])
    
    try:
        model.learn(
            total_timesteps=300000,
            callback=callback,
            progress_bar=True
        )
        print("\nENTRAÎNEMENT TERMINÉ")
    except KeyboardInterrupt:
        print("\nENTRAÎNEMENT INTERROMPU")
    
    # Sauvegarde
    model_name = "dqn_mesh_generalizable"
    model.save(model_name)
    print(f"\n Modèle sauvegardé: {model_name}.zip")
    
    envs.close()
    
    return model

def test_generalization(model_path="dqn_mesh_generalizable"):
    """
    Teste la généralisation sur n=3, 4, 5, 6
    """
    print("\n" + "="*70)
    print("TEST DE GÉNÉRALISATION")
    print("="*70)
    
    try:
        model = DQN.load(model_path)
        print("Modèle chargé!\n")
    except FileNotFoundError:
        print(f"Modèle '{model_path}.zip' introuvable.")
        return
    
    test_sizes = [4]
    noise_level = 0.8
    results = {}
    
    for n in test_sizes:
        print(f"\n{'─'*70}")
        print(f" TEST SUR n={n} ({(n-1)*4 + (n-1)**2} points)")
        print(f"{'─'*70}")
        
        env = SquareGraphEnvGeneralizable(n=n, curriculum_mode=False)
        env.noise_level = noise_level
        
        episode_results = []
        
        for episode in range(1):
            obs, _ = env.reset()
            total_reward = 0
            initial_quality = env._calculate_mesh_quality()
            
            plt.ion()
            
            for step in range(env.max_steps):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                
                if step % 20 == 0:  # Render tous les 20 steps
                    env.render()
                
                if terminated or truncated:
                    break
            
            final_quality = info['quality']
            improvement = ((initial_quality - final_quality) / initial_quality) * 100
            
            episode_results.append({
                'quality': final_quality,
                'reward': total_reward,
                'improvement': improvement,
                'intersections': info['intersections']
            })
            
            print(f"  Episode {episode+1}: Quality={final_quality:.3f}, "
                  f"Improvement={improvement:.1f}%, Intersections={info['intersections']}")
            
            plt.pause(1.0)
        
        env.close()
        
        # Statistiques
        avg_quality = np.mean([r['quality'] for r in episode_results])
        avg_improvement = np.mean([r['improvement'] for r in episode_results])
        success_rate = sum([1 for r in episode_results if r['quality'] < 0.5]) / 3 * 100
        
        results[n] = {
            'avg_quality': avg_quality,
            'avg_improvement': avg_improvement,
            'success_rate': success_rate
        }
        
        print(f"  → Moyenne: Quality={avg_quality:.3f}, "
              f"Improvement={avg_improvement:.1f}%, Success={success_rate:.0f}%")
    
    # Résumé
    print("\n" + "="*70)
    print("RÉSUMÉ DE GÉNÉRALISATION")
    print("="*70)
    print(f"\n{'n':<5} {'Points':<10} {'Quality':<12} {'Improvement':<15} {'Success':<10}")
    print("-"*70)
    
    for n in test_sizes:
        n_points = (n-1)*4 + (n-1)**2
        r = results[n]
        print(f"{n:<5} {n_points:<10} {r['avg_quality']:<12.3f} "
              f"{r['avg_improvement']:<14.1f}% {r['success_rate']:<9.0f}%")
    
    print("\n" + "="*70)
    
    # Conclusion
    if all(r['avg_quality'] < 1.0 for r in results.values()):
        print("EXCELLENTE généralisation! Fonctionne sur toutes les tailles.")
    elif all(r['avg_quality'] < 2.0 for r in results.values()):
        print("BONNE généralisation. Résultats acceptables.")
    else:
        print("Généralisation PARTIELLE. Nécessite du fine-tuning.")
    
    print("="*70)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # Mode test uniquement
        test_generalization("dqn_mesh_generalizable")
    else:
        # Mode entraînement puis test
        print("\nMode: Entraînement + Test de généralisation")
        print("Utilisez 'python train_generalizable.py test' pour tester uniquement.\n")
        
        model = train_multi_size()
        
        print("\n" + "="*70)
        print("Voulez-vous tester la généralisation maintenant? (appuyez sur Entrée)")
        input()
        
        test_generalization("dqn_mesh_generalizable")