using System;
using System.Collections;
using System.Collections.Generic;
using CardHouse;
using CardHouse.SampleGames.Solitaire;
using UnityEngine;
using System.Linq;
using Newtonsoft.Json;

public class AI_turn : MonoBehaviour
{
    // 私有字段，用于存储 IsAITurn 的实际值
    private static bool _isAITurn;
    // private static bool AI_GetCards_session;
    // 查找场景中的 Pond_Setup 实例

    // 公共静态属性 IsAITurn，支持只读访问
    public static bool IsAITurn => _isAITurn;

    // 定义一个事件，用于通知 IsAITurn 值的变化
    public static event Action<bool> OnIsAITurnChanged;

    // 设置 IsAITurn 的值，并触发事件
    public static void SetIsAITurn(bool value)
    {
        if (_isAITurn != value) // 仅当值发生变化时才触发逻辑
        {
            _isAITurn = value;
            OnIsAITurnChanged?.Invoke(_isAITurn); // 触发事件
        }
    }



    private void HandleIsAITurnChanged(bool isAITurn)
    {
        if (this == null) return; // 对象已被销毁，丢弃这次回调
        if (isAITurn)
        {
             StartCoroutine(RunAISequence()); // 当 IsAITurn 变为 true 时调用 AI_SetUp
        }
        else
        {
            Debug.Log("It's not AI's turn anymore.");
        }
    }
    //deck在Inspector面板中显示且是私有的
    [SerializeField]
    private GameObject deck;

    Pond_Setup pondSetup;
    AI_turn aiTurnInstance;
    RankManager rankManager;
    ServerManager serverManager;

     ServerManager strategyManager ;
    void Start()
    {

        // 订阅事件
        OnIsAITurnChanged += HandleIsAITurnChanged;
        pondSetup = FindObjectOfType<Pond_Setup>();

        rankManager = RankManager.Instance;
        aiTurnInstance = FindObjectOfType<AI_turn>();
        serverManager = FindObjectOfType<ServerManager>();
         strategyManager = FindObjectOfType<ServerManager>();
    }

    void OnDestroy()
    {
        // static 事件会持有订阅者引用，对象销毁时必须取消订阅，
        // 否则下次触发会回调到已销毁的实例，StartCoroutine 抛 MissingReferenceException。
        OnIsAITurnChanged -= HandleIsAITurnChanged;
    }


    List<List<int>> bestStrategy;
    public IEnumerator GetAIStrategy(Action<List<List<int>>> onComplete)
    {

        // Step 1: 获取 A 和 B 数据
        List<int> A = null;
        List<int> B = null;

        try
        {
            A = rankManager.GetAllRanks().Item1;
            B = rankManager.GetAllRanks_AIHand();
        }
        catch (Exception ex)
        {
            Debug.LogError($"❌ Error while retrieving ranks: {ex.Message}");
            onComplete?.Invoke(null);
            yield break;
        }

        if (A == null || B == null)
        {
            Debug.LogError("❌ Error: 'A' or 'B' is null after retrieving ranks.");
            onComplete?.Invoke(null);
            yield break;
        }

        // Step 2: **等待服务器返回策略**
        yield return StartCoroutine(serverManager.StrategyRequest(A, B, () =>
        {
            Debug.Log("✅ Strategy request completed!");
        }));

        // Step 3: 获取 `ServerManager`
        
        if (strategyManager == null)
        {
            Debug.LogError("❌ Error: 'strategyManager' is null. Ensure a valid ServerManager exists in the scene.");
            onComplete?.Invoke(null);
            yield break;
        }

        // Step 4: **等待数据加载完成**
        yield return new WaitUntil(() => strategyManager.isDataLoaded);

        // Step 5: 获取策略数据（纯 Transformer 单策略，server 返回 {success, predicted_move}）
        List<List<int>> bestMove = strategyManager.GetBestMove();

        if (bestMove == null)
        {
            Debug.LogError("❌ Error: bestMove is null.");
            onComplete?.Invoke(null);
            yield break;
        }

        // Step 6: 直接使用 server 返回的策略（GA/DNN 双策略已移除）
        bestStrategy = bestMove;
        Debug.Log("📋 使用 Transformer 策略");
      






      


    
        onComplete?.Invoke(bestStrategy);
    }

    void Update()
    {
 

    }

    private void AI_GetCards()
    {
        //相当于ai点了一下发牌键 ,GameObject deck
       
        deck.GetComponent<ClickDetector>().DealCardToHand();
    }



    private IEnumerator RunAISequence()
    {
        float delayBetweenSteps = 1.0f; // 设置每步之间的停顿时间

        yield return new WaitForSeconds(0.5f); // 停顿
                                               // Step 1: 清空鱼塘到弃牌堆

        rankManager.ClearPond();
        yield return new WaitForSeconds(delayBetweenSteps); // 停顿

        // Step 2: 执行 pondSetup.DealCards()  这里要确保发到鱼塘的牌无法自动匹配
        pondSetup.SetUpPond();
        //Debug.Log("-----AI获取牌-----");
        yield return new WaitForSeconds(delayBetweenSteps); // 停顿

        // Step 3: 执行 AI_GetCards()


        aiTurnInstance.AI_GetCards();


yield return new WaitForSeconds(2);

            StartCoroutine(GetAIStrategy((bestStrategy) =>
      {
        //   if (bestStrategy == null)
        //   {
        //       Debug.LogError(" AI 策略为空！");
        //       AI_turn.SetIsAITurn(false);
        //       return;
        //   }

          Debug.Log($" 成功获取 AI 策略: {JsonConvert.SerializeObject(bestStrategy)}");
          
          StartCoroutine(AIMove(bestStrategy));
      }));





    }

    public List<GameObject> ponds; // 在 Inspector 中赋值 Pond 1 到 Pond 7 从而初始化

    public GameObject handAI; // 在 Inspector 中将 AI的手牌对象拖拽上

    //能通过序号移动手牌到鱼塘的函数

    private IEnumerator AIMove(List<List<int>> bestStrategy)
    {

        
        if ( bestStrategy == null)
        {
         
            
            Debug.Log("  strategy is NULL . Exiting AIMove.");

            yield return new WaitForSeconds(5f);
            rankManager.ClearPond();
            yield return new WaitForSeconds(2f);
            SetIsAITurn(false);
            yield break;
        }



        


        // IndexBi的值均不同

        // 0<=OrderOfA[i]<=9
        // 0<=OrderOfB[i]<=2
        int[] OrderOfB = new int[3];
        int[] OrderOfA = new int[3];

        for (int i = 0; i < 3; i++)
        {
            OrderOfB[i] = bestStrategy[i][0];
            OrderOfA[i] = bestStrategy[i][1];
        }

        var handScript = handAI.GetComponent<CardGroup>();
        List<Card> CardToMove = handScript.MountedCards;

        // lenthof(CardToMove_Ordered) = 3
        // 按这个list的手牌的顺序移动手牌到鱼塘
        List<Card> CardToMove_Ordered = OrderOfB.Select(i => CardToMove[i]).ToList();

        // 检测鱼塘中每一个可插入位置
        // 1.收集非空pond 组成list<CardGroup>
        List<GameObject> NoEmptyPond = rankManager.GetNoEmptyPond();

        // 此时每个pond里挂载了一到二张牌
        // 如果pond有一张牌  那么这个pond允许被插入的位置只有一个  就是这张牌的后面 (右侧)
        // 如果pond有两张牌  那么这个pond允许被插入的位置有两个 是第一张牌的右侧(也就是第二张牌的左侧)和是第二张牌的右侧

        // 现在应该遍历NoEmptyPond上的每一个pond的每一个MountedCards  往它的两边插入
        // b在找NoEmptyPond上所有的可能的位置插入  并使用BeforeInsert和OrderOfA[i]是否相等来判断是否插入成功
        // 每个CardToMove_Ordered[i]都有且只有一个位置可以插入,也就是对应的OrderOfA[i]的位置
        for (int step = 0; step < 3; step++)
        {
            // 每次插入后NoEmptyPond都会更新
            NoEmptyPond = rankManager.GetNoEmptyPond();


            int BeforeInsert = 0;
            bool inserted = false;


            foreach (var pond in NoEmptyPond)
            {
                if (inserted) break; // 如果已经插入，跳出循环

                var PondContainer = pond.GetComponent<CardGroup>();
                var pondCards = PondContainer.MountedCards;
                //pondCards.Count只有可能是1或2
                int lengthOfMountedCards = pondCards.Count;

                // 遍历每个 pond 上的牌，查找插入位置
                for (int i = 0; i <= lengthOfMountedCards; i++)
                {
                    // 判断在这里插入的话,这个位置之前有几张牌  这样的判断要当回到第一个pond时重置
                    //BeforeInsert通过条件判断插入位置之前有几张牌 

if(pondCards.Count==1){
    if(i==0){

    }else if(i==1){
        BeforeInsert++;
    }
}

if(pondCards.Count==2){
    if(i==0){
        
    }else if(i==1)
        {
            BeforeInsert++;
        } else if(i==2){
            BeforeInsert++;
        }
}

                    // BeforeInsert++;

                    if (BeforeInsert == OrderOfA[step])
                    {
                        // Debug.Log($"BeforeInsert: {BeforeInsert}");
                        // 执行插入操作
                        PondContainer.Mount(CardToMove_Ordered[step], i);

// 插入的得分


                        // 等待插入完成并进行下一个 step
                        inserted = true;
                       
                        yield return new WaitForSeconds(5f); // 可根据需要调整等待时间
                        break;
                    }
                }
            }

               

        }

        //这些产生了一个特殊情况  当第一张牌清空了鱼塘  后续牌将无法插入  特别是后续两张牌可以得分时会失去得分机会
        //这里当AI剩余的手牌不为空时  将手牌全插入到第一个鱼塘的任意位置中

        if ((rankManager.GetAllCrads_AIHand().Count!=0) 
            && 
            (rankManager.GetAllRanks_AIHand().GroupBy(x => x).Any(g => g.Count() > 1))) {



            List<Card> left= rankManager.GetAllCrads_AIHand();

                GameObject Pond1 = rankManager.GetNo1Pond();
                var Pond1Container = Pond1.GetComponent<CardGroup>();

            foreach (Card card in left.ToList()) // 使用 ToList() 创建副本
            {
                Pond1Container.Mount(card);
            }

        }
 yield return new WaitForSeconds(2f); 
        rankManager.ClearPond();

SetIsAITurn(false);
yield return new WaitForSeconds(2f);

 
    }


}
