// Shared UI behaviors: reveal, navbar shrink, back-to-top, ripple, count-up
(function(){
  if (window.__uiInit) return; window.__uiInit = true;
  const d = document;
  // Reveal
  try{
    const obs = new IntersectionObserver((entries)=>{
      entries.forEach(en=>{ if(en.isIntersecting){ en.target.classList.add('visible'); obs.unobserve(en.target);} });
    }, {threshold:.1});
    d.querySelectorAll('.reveal').forEach(el=>obs.observe(el));
  }catch(e){ /* no-op */ }

  // Navbar shrink
  const nav = d.querySelector('.nav');
  const onScroll = ()=>{
    const y = window.scrollY||0;
    if (nav) nav.style.padding = y>10 ? '8px 16px' : '12px 20px';
    const btt = d.getElementById('backToTop') || d.querySelector('.back-to-top');
    if (btt) btt.style.display = y>600 ? 'block' : 'none';
  };
  window.addEventListener('scroll', onScroll, {passive:true});
  onScroll();

  // Back to top button (create if absent)
  let back = d.getElementById('backToTop') || d.querySelector('.back-to-top');
  if (!back){
    back = d.createElement('button');
    back.className = 'back-to-top'; back.id = 'backToTop'; back.title = 'Back to top';
    back.innerHTML = '<i class="fas fa-arrow-up"></i>';
    d.body.appendChild(back);
  } else {
    // ensure it has proper class
    if (!back.classList.contains('back-to-top')) back.classList.add('back-to-top');
  }
  back.addEventListener('click', ()=>window.scrollTo({top:0, behavior:'smooth'}));

  // Ripple
  d.addEventListener('click', (e)=>{
    const btn = e.target.closest('.ripple');
    if(!btn) return;
    const r = d.createElement('span'); r.className='rp';
    const rect = btn.getBoundingClientRect(); const size = Math.max(rect.width, rect.height);
    r.style.width = r.style.height = `${size}px`;
    r.style.left = `${e.clientX - rect.left - size/2}px`; r.style.top = `${e.clientY - rect.top - size/2}px`;
    btn.appendChild(r); setTimeout(()=>r.remove(),650);
  });

  // Count-up helper (analytics)
  try{
    const nums = d.querySelectorAll('.num[data-target]');
    if(nums.length){
      const numObs = new IntersectionObserver((ents,ob)=>{
        ents.forEach(en=>{
          if(!en.isIntersecting) return; const el=en.target; const target=parseInt(el.getAttribute('data-target')||'0',10); const start=performance.now(); const dur=1200;
          const step=(now)=>{const p=Math.min(1,(now-start)/dur); el.textContent=Math.floor(target*(1-Math.pow(1-p,3))); if(p<1) requestAnimationFrame(step);}; requestAnimationFrame(step); ob.unobserve(el);
        });
      },{threshold:.6});
      nums.forEach(n=>numObs.observe(n));
    }
  }catch(e){ /* no-op */ }

  // Theme switcher with persistence
  (function(){
    const THEMES = ['theme-indigo','theme-teal','theme-amber','theme-emerald','theme-slate','theme-crimson'];
    const KEY = 'aimbot_theme';
    const apply = (cls)=>{
      THEMES.forEach(t=>d.body.classList.remove(t));
      if (cls && THEMES.includes(cls)) d.body.classList.add(cls); else d.body.classList.add('theme-indigo');
    };
    // Initial
    apply(localStorage.getItem(KEY));
    // Hook select if present
    const sel = d.getElementById('themeSelect');
    if (sel){
      // Ensure options
      if (!sel.children.length){
        sel.innerHTML = `
          <option value="theme-indigo">Indigo</option>
          <option value="theme-teal">Teal</option>
          <option value="theme-amber">Amber</option>
          <option value="theme-emerald">Emerald</option>
          <option value="theme-slate">Slate</option>
          <option value="theme-crimson">Crimson</option>`;
      }
      const cur = localStorage.getItem(KEY) || 'theme-indigo';
      sel.value = cur;
      sel.addEventListener('change', ()=>{ const v = sel.value; localStorage.setItem(KEY, v); apply(v); });
    }
  })();
})();
